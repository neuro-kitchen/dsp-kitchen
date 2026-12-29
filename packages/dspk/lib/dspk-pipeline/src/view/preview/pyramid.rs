use kitchen_threads::lock;

use super::background::Teller;
#[cfg(not(target_family = "wasm"))]
use super::background::{Failures, YIELD_TO_VIEWS_SECS, builder_values, views_active};
use super::compute::merge_part;
use super::*;

/// How long a chain is viewed before its overview is built: a parameter being dragged makes a new
/// chain per value, and those are not worth processing whole.
#[cfg(not(target_family = "wasm"))]
const OVERVIEW_AFTER_SECS: f64 = 1.5;

/// One overview is built at a time (each takes the device and the recording's reads for seconds).
#[cfg(not(target_family = "wasm"))]
static OVERVIEW_PASS: Mutex<()> = Mutex::new(());

/// The unbuilt pages of `within` nearest `mid` (the later one first): consecutive, at most `most`
/// (one when a pass holds less than a page).
fn next_pages(built: impl Fn(u64) -> bool, mid: u64, within: Range<u64>, most: u64) -> Option<Range<u64>> {
    let mid = mid.min(within.end.saturating_sub(1));
    let first = (0..within.end.max(mid + 1))
        .flat_map(|d| [mid.checked_add(d), mid.checked_sub(d)])
        .flatten()
        .find(|p| within.contains(p) && !built(*p))?;
    let last = (first + 1..within.end.min(first + most.max(1))).take_while(|&p| !built(p)).last().unwrap_or(first);
    Some(first..last + 1)
}

impl Preview {
    /// Attaches a resumable min/max [`Pyramid`] (mmapped `drv/<drv_uuid>_drv_<source>.minmax` or
    /// in-memory) to hold the final op's zoomed-out overview.
    pub fn attach_pyramid(&self, pyramid: Arc<Pyramid>) {
        let _ = self.pyramid.set(pyramid);
    }

    /// The attached processed pyramid, if any.
    pub fn pyramid(&self) -> Option<&Arc<Pyramid>> {
        self.pyramid.get()
    }

    /// Whether the processed pyramid is built completely and its background GPU builder has
    /// finished releasing its device workspace.
    pub fn is_pyramid_complete(&self) -> bool {
        !self.building_pyramid.load(Ordering::SeqCst) && self.pyramid.get().is_some_and(|p| p.is_complete())
    }

    /// Steers the background GPU pyramid builder toward `sample` and starts it if needed.
    pub fn focus_pyramid(&self, sample: u64) {
        self.focus.store(sample, Ordering::Relaxed);
        self.start_pyramid_builder(false);
    }

    /// Registers a listener notified whenever pages of the processed pyramid complete.
    pub fn watch(&self, on_progress: OnProgress) {
        lock(&self.listeners).push(on_progress);
    }

    /// Progress of the processed pyramid (`None` when no pyramid is attached).
    pub fn pyramid_progress(&self) -> Option<Progress> {
        let p = self.pyramid.get()?;
        Some(Progress { filled: 0..0, done: p.done_samples(), total: p.samples() })
    }

    /// Built-column map of the processed pyramid (`None` when no pyramid is attached).
    pub fn pyramid_built(&self, columns: usize) -> Option<Vec<bool>> {
        Some(self.pyramid.get()?.built_columns(columns))
    }

    /// Starts the background GPU pyramid builder if a pyramid is attached, not complete, and its
    /// builder did not give up. `soon == false`: debounced by [`OVERVIEW_AFTER_SECS`] so rapid
    /// parameter drags in a zoomed-in view don't thrash the GPU or disk; `soon == true`: starts
    /// promptly for zoomed-out views.
    pub(super) fn start_pyramid_builder(&self, soon: bool) {
        #[cfg(target_family = "wasm")]
        let _ = soon;
        #[cfg(not(target_family = "wasm"))]
        {
            let Some(pyramid) = self.pyramid.get().cloned() else { return };
            if pyramid.is_complete() || self.pyramid_failed.load(Ordering::SeqCst) {
                return;
            }
            let Some(me) = self.me.get().cloned() else { return };
            if self.building_pyramid.swap(true, Ordering::SeqCst) {
                return;
            }
            let (focus, cancel) = (self.focus.clone(), self.pyramid_cancel.clone());
            let mut teller = Teller::new(pyramid.clone(), self.listeners.clone());
            let building = self.building_pyramid.clone();
            let spawned = std::thread::Builder::new().name("dspk-drv-pyramid".into()).spawn(move || {
                // Debounce in small steps so cancellation (e.g. a chain edited and replaced)
                // stops promptly without thrashing the GPU or disk
                let delay = if soon { YIELD_TO_VIEWS_SECS } else { OVERVIEW_AFTER_SECS };
                let t0 = Instant::now();
                while t0.elapsed().as_secs_f64() < delay {
                    if cancel.load(Ordering::Relaxed) || me.strong_count() == 0 {
                        building.store(false, Ordering::SeqCst);
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                {
                    // One chain's overview at a time
                    let _pass = lock(&OVERVIEW_PASS);
                    if let Err(e) = Self::build_pyramid(&me, &pyramid, &focus, &cancel, &mut teller)
                        && let Some(p) = me.upgrade()
                    {
                        p.give_up(&p.pyramid_failed, "overview builder", &e);
                    }
                    // Its buffers are given back before the overview is said to be complete
                    if let Ok(client) = Self::client() {
                        let _ = cubecl::future::block_on(client.sync());
                    }
                }
                building.store(false, Ordering::SeqCst);
                teller.tell(true);
            });
            if spawned.is_err() {
                self.building_pyramid.store(false, Ordering::SeqCst);
            }
        }
    }

    /// Fills `pyramid` progressively outward from `focus` on the GPU, committing each completed
    /// page directly into the mmapped file and telling the listeners. Never discards completed
    /// pages on pause, VRAM pressure, or cancellation. An error: the builder gave up.
    #[cfg(not(target_family = "wasm"))]
    fn build_pyramid(
        me: &Weak<Preview>,
        pyramid: &Pyramid,
        focus: &AtomicU64,
        cancel: &AtomicBool,
        teller: &mut Teller,
    ) -> DspResult<()> {
        let stop = || cancel.load(Ordering::Relaxed) || me.strong_count() == 0;
        let (source, group, stages, budget) = {
            let Some(p) = me.upgrade() else { return Ok(()) };
            (p.recipe.0.clone(), p.recipe.1.clone(), p.recipe.2.clone(), p.budget.clone())
        };
        if stop() || pyramid.is_complete() {
            return Ok(());
        }
        // Small fixed passes: the overview fills in the background page by page, and its
        // buffers stay small beside the views' (a share of the budget cost ~620 MiB a chain)
        let builder = Preview::new(source, group, stages)?.with_budget(budget.clone());
        let values = builder_values(builder.group.len(), builder.halo);
        let builder = Arc::new(builder.with_max_values(values));
        Preview::register(&builder);
        let client = Self::client()?;
        let tile = builder.tile_or_err()?;
        let (pages, page_samples) = (pyramid.pages(), pyramid.page_samples());
        let mut failures = Failures::default();

        while !stop() {
            // The unbuilt pages nearest the current viewport center
            let mid = focus.load(Ordering::Relaxed) / page_samples;
            let Some(next) = next_pages(|p| pyramid.page_built(p), mid, 0..pages, tile / page_samples) else { break };
            let range = pyramid.page_range(next.start).start..pyramid.page_range(next.end - 1).end;
            // What one block of it takes (a page wider than a tile is processed in tiles)
            let block = tile.min(range.end - range.start) + (builder.halo.0 + builder.halo.1) as u64 + 2 * READ_GRID;
            let need = Self::BUFFERS_PER_BLOCK * (builder.group.len() * size_class(block as usize) * 4) as u64;
            // Yield while a view is actively drawing or VRAM is tight
            while !stop() && (views_active() || !budget.fits(need, Some(&client))) {
                teller.tell(false);
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if stop() {
                break;
            }
            match cubecl::future::block_on(builder.build_pages(pyramid, next)) {
                Ok(()) => {
                    failures.clear();
                    teller.built(range);
                }
                Err(e) => {
                    tracing::debug!("overview pages over {range:?}: {e}");
                    let Some(wait) = failures.retry_in(&e) else { return Err(e) };
                    std::thread::sleep(wait);
                }
            }
        }
        Ok(())
    }

    /// In a browser: builds the pyramid's unbuilt pages nearest `range` (one segment at a time,
    /// awaiting the device) for about `budget_ms`, and tells the listeners. What is not built yet
    /// is drawn empty and marked incomplete; the view asks again.
    #[cfg(target_family = "wasm")]
    pub(super) async fn fill_pyramid_near(&self, range: &Range<u64>, budget_ms: f64) {
        let Some(pyramid) = self.pyramid.get().cloned() else { return };
        let t0 = Instant::now();
        let page_samples = pyramid.page_samples();
        let most = self.tile_samples().unwrap_or(0) as u64 / page_samples;
        let within = range.start / page_samples..range.end.div_ceil(page_samples).min(pyramid.pages());
        let mid = (range.start + range.end) / 2 / page_samples;
        let mut teller = Teller::new(pyramid.clone(), self.listeners.clone());
        while ms(t0) < budget_ms {
            let Some(next) = next_pages(|p| pyramid.page_built(p), mid, within.clone(), most) else { break };
            let filled = pyramid.page_range(next.start).start..pyramid.page_range(next.end - 1).end;
            if self.build_pages(&pyramid, next).await.is_err() {
                break;
            }
            teller.built(filled);
        }
        teller.tell(true);
    }

    /// Computes `pages` of `pyramid` in one pass and commits each (its ready bit is persisted
    /// immediately in a file).
    async fn build_pages(&self, pyramid: &Pyramid, pages: Range<u64>) -> DspResult<()> {
        let base = pyramid.base();
        let range = pyramid.page_range(pages.start).start..pyramid.page_range(pages.end - 1).end;
        let count = (range.end - range.start).div_ceil(base) as usize;
        let part = self.reduce_buckets_async(range, base, count).await?;
        let rows = self.out_channels.len();
        let mut off = 0;
        for page in pages {
            let n = pyramid.page_buckets(page);
            let mut page_rows = Vec::with_capacity(rows * n);
            for r in 0..rows {
                page_rows.extend_from_slice(&part[r * count + off..r * count + off + n]);
            }
            pyramid.build_page_from_buckets(page, &page_rows)?;
            if !pyramid.page_built(page) {
                return Err(DspError::ComputeError(format!("page {page} of the overview was not kept")));
            }
            off += n;
        }
        Ok(())
    }

    /// Reduces `range` on the GPU into `count` exact level-0 buckets of `base` samples (before
    /// `finish`, so empty buckets remain [`EMPTY`], as [`Pyramid::build_page_from_buckets`] expects).
    pub(super) async fn reduce_buckets_async(
        &self,
        range: Range<u64>,
        base: u64,
        count: usize,
    ) -> DspResult<Vec<[f32; 2]>> {
        let nch = self.group.len();
        let columns = Columns::Buckets { origin: range.start, size: base, count };
        if self.fits_one_block(range.end - range.start) {
            self.block_async(range.clone(), false).await?;
            let (client, rows, read) = self.block_rows(&range)?;
            return self.reduce(client, rows, read, range, columns, count).await;
        }
        let tile = self.tile_or_err()?;
        let client = Self::client()?;
        let mut timings = PreviewTimings::default();
        let mut acc = vec![EMPTY; nch * count];
        let mut start = range.start;
        while start < range.end {
            let want = start..(start + tile).min(range.end);
            let read = self.read_range(&want);
            self.make_room(&read, 0, Some(&client));
            let (mut ws, capacity) = {
                let mut state = self.state.lock().unwrap();
                self.workspace(&mut state, (read.end - read.start) as usize)?
            };
            let processed = self.process(&mut ws, &read, false, None, &mut timings).await?;
            let c = ws.client().clone();
            self.state.lock().unwrap().workspace = Some((ws, capacity));
            let part = self.reduce(c, processed, read, want.clone(), columns, count).await?;
            merge_part(&mut acc, part);
            start = want.end;
        }
        Ok(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_nearest_the_middle_come_first_in_runs_a_pass_holds() {
        let built = |done: &'static [u64]| move |p: u64| done.contains(&p);
        assert_eq!(next_pages(built(&[]), 4, 0..10, 3), Some(4..7));
        assert_eq!(next_pages(built(&[4, 5, 7]), 4, 0..10, 3), Some(3..4));
        assert_eq!(next_pages(built(&[4, 3, 7]), 4, 0..10, 3), Some(5..7));
        assert_eq!(next_pages(built(&[]), 99, 0..10, 0), Some(9..10), "a page wider than a pass");
        assert_eq!(next_pages(built(&[4, 5]), 4, 4..6, 3), None, "only within the window");
        assert_eq!(next_pages(built(&[]), 0, 0..0, 3), None);
    }
}
