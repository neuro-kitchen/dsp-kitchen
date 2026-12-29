//! A preview's input: the recording read on the host (ahead of time when a reader says what comes
//! next) and sent to the device, its uploaded windows kept there ([`InputCache`]), or another
//! preview's output.

use kitchen_threads::lock;

use super::*;

/// Uploaded inputs kept per recording (each one window of the group on the device).
const INPUTS_KEPT: usize = 2;

/// How a recording's samples go to the device. All give the same values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreviewInput {
    /// [`Self::Original`] until [`Self::Frames`] is measured faster on cuda and wgpu.
    #[default]
    Auto,
    /// The group's channels, picked and transposed on the host.
    Original,
    /// The file's interleaved bytes as they are, transposed on the device, where the source stores
    /// them so (`.bin`) and the group is at least half of its channels; else [`Self::Original`].
    Frames,
}

impl PreviewInput {
    /// Every variant and its name.
    pub const ALL: [(Self, &'static str); 3] =
        [(Self::Auto, "auto"), (Self::Original, "original"), (Self::Frames, "frames")];
}

impl std::str::FromStr for PreviewInput {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .find(|(_, n)| *n == s)
            .map(|(v, _)| *v)
            .ok_or_else(|| format!("unknown preview input {s:?}: {}", Self::ALL.map(|(_, n)| n).join(", ")))
    }
}

/// What is read on the host for the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HostForm {
    /// float32 rows, scaled.
    Scaled,
    /// Rows of stored values.
    Stored,
    /// Interleaved frames of every channel, stored values.
    Frames,
}

/// Samples read on the host: their bytes, type and form.
pub(super) type HostInput = (Vec<u8>, SampleFormat, HostForm);

/// Where a preview's input comes from.
pub(super) enum Input {
    /// The recording: read (its stored values, when the source gives them) and uploaded, or taken
    /// from the cache of uploaded windows.
    Recording { stored: bool, cache: Option<Arc<InputCache>> },
    /// Another preview's output, on the device: a branch, whose chain starts with that one's.
    Prefix(Arc<Preview>),
}

/// The uploaded (and scaled) input windows of a recording's groups, kept on the device: a chain
/// edited, or an op turned on or off, runs on the window already uploaded instead of reading and
/// uploading it again. Shared by every preview of a recording ([`ProcessedChains`](crate::view::ProcessedChains)).
/// Charged to a [`DeviceBudget`] ([`Self::with_budget`]): released, it uploads again.
pub struct InputCache {
    kept: Mutex<Vec<((usize, Vec<usize>, Range<u64>), Handle, u64)>>,
    id: usize,
    budget: Option<Arc<DeviceBudget>>,
}

impl Default for InputCache {
    fn default() -> Self {
        Self { kept: Mutex::default(), id: next_id(), budget: None }
    }
}

impl InputCache {
    /// A cache whose inputs are charged to `budget` (and released when others need the room).
    pub fn with_budget(budget: Arc<DeviceBudget>) -> Arc<Self> {
        let cache = Arc::new(Self { kept: Mutex::default(), id: next_id(), budget: Some(budget.clone()) });
        let weak: Weak<dyn Holder> = Arc::downgrade(&(cache.clone() as Arc<dyn Holder>));
        budget.register(cache.id, weak);
        cache
    }

    pub(super) fn get(&self, key: &(usize, Vec<usize>, Range<u64>)) -> Option<Handle> {
        let kept = lock(&self.kept);
        let found = kept.iter().find(|(k, _, _)| k == key).map(|(_, h, _)| h.clone());
        if found.is_some()
            && let Some(b) = &self.budget
        {
            b.touch(self.id);
        }
        found
    }

    #[cfg(not(target_family = "wasm"))]
    fn has(&self, key: &(usize, Vec<usize>, Range<u64>)) -> bool {
        lock(&self.kept).iter().any(|(k, _, _)| k == key)
    }

    /// Keeps `input` (`bytes` on the device) for `key`, making room in the budget first.
    pub(super) fn put(&self, key: (usize, Vec<usize>, Range<u64>), input: Handle, bytes: u64, client: &Client) {
        let total = {
            let mut kept = lock(&self.kept);
            kept.retain(|(k, _, _)| *k != key);
            if kept.len() >= INPUTS_KEPT {
                kept.remove(0);
            }
            kept.iter().map(|(_, _, b)| b).sum::<u64>() + bytes
        };
        if let Some(b) = &self.budget {
            b.make_room(self.id, total, Some(client));
        }
        let mut kept = lock(&self.kept);
        kept.push((key, input, bytes));
        if let Some(b) = &self.budget {
            b.charge(self.id, kept.iter().map(|(_, _, b)| b).sum(), 0);
        }
    }

    /// Forgets the kept inputs (a batch job takes the device).
    pub fn clear(&self) {
        lock(&self.kept).clear();
        if let Some(b) = &self.budget {
            b.charge(self.id, 0, 0);
        }
    }
}

impl Holder for InputCache {
    fn release(&self, full: bool) -> Option<u64> {
        if !full {
            return Some(0);
        }
        let mut kept = self.kept.try_lock().ok()?;
        let bytes = kept.iter().map(|(_, _, b)| b).sum();
        kept.clear();
        Some(bytes)
    }
}

/// A window of the recording being read on a thread of its own.
#[cfg(not(target_family = "wasm"))]
pub(super) type Prefetch = (Range<u64>, std::thread::JoinHandle<DspResult<HostInput>>);

impl Preview {
    /// `group`'s samples from `source` over `read` as the device takes them: stored values as they
    /// are, else float32 scaled on the host (scaling 1, 0 on the device).
    fn read_host_input(
        source: &dyn RecordingSource,
        group: &[usize],
        form: HostForm,
        read: &Range<u64>,
    ) -> DspResult<HostInput> {
        let (n, nch) = ((read.end - read.start) as usize, group.len());
        let format = source.info().format;
        if form == HostForm::Frames {
            let mut bytes = vec![0u8; source.info().channel_count() * n * format.bytes()];
            if source.read_stored_frames(read.clone(), &mut bytes)? {
                return Ok((bytes, format, HostForm::Frames));
            }
        }
        if form != HostForm::Scaled {
            let mut bytes = vec![0u8; nch * n * format.bytes()];
            source.read_stored(group, read.clone(), &mut bytes).map(|_| (bytes, format, HostForm::Stored))
        } else {
            let mut values = vec![0.0f32; nch * n];
            source
                .read(group, read.clone(), &mut values)
                .map(|_| (values.iter().flat_map(|v| v.to_le_bytes()).collect(), SampleFormat::F32, HostForm::Scaled))
        }
    }

    /// How this preview reads the recording ([`PreviewInput`]).
    fn host_form(&self) -> HostForm {
        match self.input {
            Input::Recording { stored: true, .. } => {
                // A small group of a wide file: rows (frames would send channels nobody reads)
                let frames = self.input_way == PreviewInput::Frames
                    && 2 * self.group.len() >= self.source.info().channel_count()
                    && self.source.read_stored_frames(0..0, &mut []).unwrap_or(false);
                if frames { HostForm::Frames } else { HostForm::Stored }
            }
            _ => HostForm::Scaled,
        }
    }

    /// The group's samples over `read` as the device takes them.
    pub(super) fn host_input(&self, read: &Range<u64>) -> DspResult<HostInput> {
        Self::read_host_input(self.source.as_ref(), &self.group, self.host_form(), read)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn spawn_prefetch(&self, next_after: Range<u64>) -> Option<Prefetch> {
        let Input::Recording { cache, .. } = &self.input else { return None };
        let key = (Arc::as_ptr(&self.source) as *const () as usize, self.group.clone(), next_after.clone());
        if cache.as_ref().is_some_and(|c| c.has(&key)) {
            return None;
        }
        let (source, group, form, read) =
            (self.source.clone(), self.group.clone(), self.host_form(), next_after.clone());
        let handle = std::thread::Builder::new()
            .name("dspk-tile-read".into())
            .spawn(move || Self::read_host_input(source.as_ref(), &group, form, &read))
            .ok()?;
        Some((next_after, handle))
    }

    /// Reads the recording for the window `range` on a thread of its own, for a reader that goes
    /// through windows in order (the device works on one while the next is read). Only the newest
    /// is kept, and nothing is read that the device already holds. Nothing in a browser.
    pub fn read_ahead(&self, range: Range<u64>) {
        #[cfg(not(target_family = "wasm"))]
        if self.fits_one_block(range.end - range.start) {
            let (_, read) = self.plan(range, false);
            let mut ahead = lock(&self.ahead);
            if ahead.as_ref().is_none_or(|(r, _)| *r != read) {
                *ahead = self.spawn_prefetch(read);
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = range;
    }

    /// What [`Self::read_ahead`] read, when it is `read`.
    pub(super) fn take_ahead(&self, read: &Range<u64>) -> Option<DspResult<HostInput>> {
        #[cfg(not(target_family = "wasm"))]
        {
            let (_, handle) = lock(&self.ahead).take_if(|(r, _)| r == read)?;
            // A reader that panicked: read it here
            handle.join().ok()
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = read;
            None
        }
    }
}
