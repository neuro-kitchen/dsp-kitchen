//! The chains made for a recording's views, kept so views share what they have in common.
//!
//! A chain's **key** is its source and channels, then each step's key ([`crate::chain::step_key`]:
//! the op's version and the node as JSON): the same chain asked again is the one kept. Every chain
//! runs whole, as one flat chain (its device memory does not grow with the number of ops). What
//! chains share is their input: every chain of a recording reads its windows through one
//! [`InputCache`], so an edited chain over the window already on screen does not read and upload it
//! again.
//!
//! [`ProcessedChains::signal_editing`] can keep the chain up to the step being edited as a chain
//! of its own ([`ProcessedSignal::after`]), so each new value of the step reruns only from there.
//! The views do not use it: they ask for flat chains.
//!
//! A **whitening** is fitted on the signal of the steps before it, which reads the recording
//! (seconds). Fits are kept by the key of the chain up to them; a chain that needs one not fitted
//! yet is answered with a [`FitJob`] for the caller to run where it may wait (the app in the
//! background, a server at once; a browser cannot fit yet), then [`ProcessedChains::put_fit`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[cfg(not(target_family = "wasm"))]
use dspk::view::{FILE_BASE, PyramidIdentity};
use dspk::view::{Pyramid, SignalBackend, View};
use dspk_ops::Stage;
use dspk_ops::base::RecordingSource;
use dspk_ops::spatial::SpatialWhitening;
use kitchen_threads::lock;
use sha2::{Digest, Sha256};

use super::budget::{DeviceBudget, next_id};
use super::cached::CachedSource;
#[cfg(not(target_family = "wasm"))]
use super::drv_cache::DrvCache;
use super::plan::{ViewPlan, view_plan};
#[cfg(not(target_family = "wasm"))]
use super::preview::tiles::TILE_DISK_BYTES;
use super::preview::tiles::{TILE_MEMORY_BYTES, TileStore};
use super::preview::{InputCache, SUMMARY_BUCKET};
use super::processed::ProcessedSignal;
use crate::WhitenFit;

/// Virtual-voice chains kept per recording: what they keep on the device is bounded by
/// [`DeviceBudget`] (released chains keep their plan and fit, and recompute when asked again).
const CHAINS_KEPT: usize = 8;

/// Anonymous derived slots kept in `by_drv` for un-named server requests (`dspk serve`).
const ANON_DRV_KEPT: usize = 2;

/// What [`ProcessedChains::signal`] gives.
pub enum Made {
    /// The chain's processed signal.
    Ready(Arc<ProcessedSignal>),
    /// A whitening of the chain is not fitted yet: run the job, give its result to
    /// [`ProcessedChains::put_fit`], and ask again.
    NeedsFit(FitJob),
}

/// A whitening to fit: on `source`'s `group` through the steps `before` it.
pub struct FitJob {
    /// The key of the chain up to the whitening (where the fit is kept).
    pub key: String,
    pub source: Arc<dyn RecordingSource>,
    pub group: Vec<usize>,
    pub before: Vec<Stage>,
    pub fit: WhitenFit,
}

impl FitJob {
    /// Fits the whitening on the default compute target (reads the recording: seconds).
    pub fn run(&self) -> Result<SpatialWhitening, String> {
        let target = dspk_ops::base::ComputeTarget::from_env().map_err(|e| e.to_string())?;
        crate::fit_whitening(target, self.source.as_ref(), &self.group, &self.before, &self.fit)
            .map_err(|e| e.to_string())
    }
}

/// The chains made for one recording, by key, most recent last; and the whitenings fitted.
/// Files the ops name (a remap's channel map) are read from `base_dir`.
pub struct ProcessedChains {
    base_dir: PathBuf,
    /// Recording path on disk when this chain table serves a specific recording (`dspk serve`):
    /// enables disk-backed mmapped pyramids under `.dspk/cache/<rec>/drv/` instead of in-memory RAM.
    recording_path: Option<PathBuf>,
    /// What keeps the files of these chains within a size (`dspk serve`).
    #[cfg(not(target_family = "wasm"))]
    drv_cache: Option<Arc<DrvCache>>,
    /// Named derived chains: strictly one flat `ProcessedSignal` slot per `drv_id`.
    by_drv: Mutex<HashMap<String, (Vec<String>, Arc<ProcessedSignal>)>>,
    made: Mutex<Vec<(Vec<String>, Arc<ProcessedSignal>)>>,
    /// Chains asked by their ops as JSON (a page's requests carry them), by (channels, ops).
    asked: Mutex<Vec<((Vec<usize>, Vec<String>), Arc<ProcessedSignal>)>>,
    fitted: Mutex<HashMap<String, SpatialWhitening>>,
    /// The recording's uploaded windows, shared by its chains.
    inputs: Arc<InputCache>,
    /// What every chain keeps on the device is charged to.
    budget: Arc<DeviceBudget>,
    /// These chains' entries in the RAM cache (decoded recording blocks) are under `chains:{id}:`;
    /// dropped with them.
    id: usize,
    /// Each source read through the RAM cache, made once (by its key and the source itself): every
    /// chain of a source reads the same one, so the uploaded windows ([`InputCache`], keyed by it)
    /// serve them all.
    cached: Mutex<Vec<(String, usize, Arc<dyn RecordingSource>)>>,
}

impl Drop for ProcessedChains {
    fn drop(&mut self) {
        dspk_ops::base::memory::host_cache().forget_prefix(&format!("chains:{}:", self.id));
    }
}

impl ProcessedChains {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self::with_budget(base_dir, DeviceBudget::global())
    }

    /// A chain table bound to a recording file on disk (`dspk serve`): derived chains persist
    /// their mmapped pyramids under `.dspk/cache/<rec>/drv/` instead of holding them in RAM.
    pub fn for_recording(recording: &Path) -> Self {
        let base_dir = recording.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut chains = Self::with_budget(base_dir, DeviceBudget::global());
        chains.recording_path = Some(recording.to_path_buf());
        chains
    }

    /// The same, the files its chains make counted in `cache` and in use as long as they live.
    #[cfg(not(target_family = "wasm"))]
    pub fn with_drv_cache(mut self, cache: Arc<DrvCache>) -> Self {
        self.drv_cache = Some(cache);
        self
    }

    /// [`Self::new`] charging the chains' device memory to `budget` (tests; the process's budget is
    /// sized from the device).
    pub fn with_budget(base_dir: impl Into<PathBuf>, budget: Arc<DeviceBudget>) -> Self {
        let inputs = InputCache::with_budget(budget.clone());
        Self {
            base_dir: base_dir.into(),
            recording_path: None,
            #[cfg(not(target_family = "wasm"))]
            drv_cache: None,
            by_drv: Mutex::default(),
            made: Default::default(),
            asked: Default::default(),
            fitted: Default::default(),
            inputs,
            budget,
            id: next_id(),
            cached: Mutex::default(),
        }
    }

    /// The device budget the chains are charged to.
    pub fn budget(&self) -> &Arc<DeviceBudget> {
        &self.budget
    }

    /// Where files the ops name are read from.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// The processed signal of `plan` (a view's chain, [`view_plan`]) over `source` (`raw`
    /// answers what the chain does not process), `source_key` naming the source among a
    /// recording's. Always executes as one flat [`ChainWorkspace`] (constant GPU memory
    /// regardless of op count); a whitening not fitted yet is a [`Made::NeedsFit`].
    pub fn signal(
        &self,
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        source_key: &str,
        plan: &ViewPlan,
    ) -> Result<Made, String> {
        self.signal_editing(raw, source, source_key, plan, None)
    }

    /// The flat processed signal for a named derived chain (`drv_id`), backed by its resumable
    /// mmapped pyramid at `<dir>/.dspk/cache/<rec>/drv/<drv_id>_drv_<source_key>.minmax` when
    /// `recording_path` is provided (else in memory).
    ///
    /// Strictly one slot is kept per `drv_id`: changing the chain replaces the slot in place
    /// (immediately freeing the old GPU buffers) and resets the mmapped `.minmax` file in place.
    pub fn signal_for_drv(
        &self,
        drv_id: &str,
        recording_path: Option<&Path>,
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        source_key: &str,
        plan: &ViewPlan,
    ) -> Result<Made, String> {
        let (key, stages) = match self.resolve_stages(&source, source_key, plan) {
            Ok(v) => v,
            Err(job) => return Ok(Made::NeedsFit(job)),
        };
        if let Some((existing_key, signal)) = lock(&self.by_drv).get(drv_id).cloned()
            && existing_key == key
        {
            return Ok(Made::Ready(signal));
        }
        let built = self.build_flat(
            raw,
            source.clone(),
            source_key,
            plan.group.clone(),
            stages,
            &key,
            recording_path.map(|p| (p, drv_id)),
        )?;
        let old = lock(&self.by_drv).insert(drv_id.to_string(), (key, built.clone()));
        // The chain it replaces goes from every list (its device memory with it, once the views
        // draw the new one)
        if let Some((_, old)) = old {
            self.forget_signal(&old);
        }
        Ok(Made::Ready(built))
    }

    /// `signal` dropped from the kept chains, and the device asked to give its memory back.
    fn forget_signal(&self, signal: &Arc<ProcessedSignal>) {
        lock(&self.made).retain(|(_, s)| !Arc::ptr_eq(s, signal));
        lock(&self.asked).retain(|(_, s)| !Arc::ptr_eq(s, signal));
        signal.stop_background();
        super::preview::Preview::release_unused_memory(std::time::Duration::from_millis(1500));
    }

    /// [`Self::signal`], keeping the chain up to op `editing` (when `0 < k < stages.len()`) as a
    /// reusable 1-level GPU prefix so parameter drags re-run only steps `k..` on the device.
    pub fn signal_editing(
        &self,
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        source_key: &str,
        plan: &ViewPlan,
        editing: Option<usize>,
    ) -> Result<Made, String> {
        let (key, stages) = match self.resolve_stages(&source, source_key, plan) {
            Ok(v) => v,
            Err(job) => return Ok(Made::NeedsFit(job)),
        };
        if let Some((_, p)) = lock(&self.made).iter().find(|(c, _)| *c == key) {
            return Ok(Made::Ready(p.clone()));
        }
        if let Some(k) = editing.filter(|&k| k > 0 && k < stages.len()) {
            let prefix_key = key[..k + 1].to_vec();
            let prefix = {
                let mut made = lock(&self.made);
                made.iter().position(|(c, _)| *c == prefix_key).map(|i| {
                    let entry = made.remove(i);
                    let sig = entry.1.clone();
                    made.push(entry);
                    sig
                })
            };
            let prefix = match prefix {
                Some(p) => p,
                None => {
                    let cached = self.cached_source(source.clone(), source_key);
                    let p = Arc::new(
                        ProcessedSignal::with_budget(
                            raw,
                            cached,
                            plan.group.clone(),
                            stages[..k].to_vec(),
                            self.inputs.clone(),
                            self.budget.clone(),
                        )
                        .map_err(|e| e.to_string())?,
                    );
                    self.keep_made(prefix_key, p.clone());
                    p
                }
            };
            let built = Arc::new(ProcessedSignal::after(&prefix, stages[k..].to_vec()).map_err(|e| e.to_string())?);
            self.attach_pyramid(&built, &source, source_key, &key, None);
            self.keep_made(key, built.clone());
            return Ok(Made::Ready(built));
        }
        let built = self.build_flat(raw, source, source_key, plan.group.clone(), stages, &key, None)?;
        self.keep_made(key, built.clone());
        Ok(Made::Ready(built))
    }

    fn keep_made(&self, key: Vec<String>, signal: Arc<ProcessedSignal>) {
        let mut made = lock(&self.made);
        made.retain(|(c, _)| *c != key);
        if made.len() >= CHAINS_KEPT {
            made.remove(0);
        }
        made.push((key, signal));
    }

    fn resolve_stages(
        &self,
        source: &Arc<dyn RecordingSource>,
        source_key: &str,
        plan: &ViewPlan,
    ) -> Result<(Vec<String>, Vec<Stage>), FitJob> {
        let group = plan.group.clone();
        let mut stages: Vec<Stage> = plan.steps.iter().map(|(_, st)| st.clone()).collect();
        let key = chain_key(source_key, plan);
        for (at, fit) in &plan.fits {
            let up_to = key[..at + 2].join("\n");
            match lock(&self.fitted).get(&up_to) {
                Some(w) => stages[*at] = Stage::SpatialWhitening(w.clone()),
                None => {
                    return Err(FitJob {
                        key: up_to,
                        source: source.clone(),
                        group,
                        before: stages[..*at].to_vec(),
                        fit: *fit,
                    });
                }
            }
        }
        Ok((key, stages))
    }

    fn build_flat(
        &self,
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        source_key: &str,
        group: Vec<usize>,
        stages: Vec<Stage>,
        key: &[String],
        drv_file: Option<(&Path, &str)>,
    ) -> Result<Arc<ProcessedSignal>, String> {
        let cached = self.cached_source(source.clone(), source_key);
        let built = Arc::new(
            ProcessedSignal::with_budget(raw, cached, group, stages, self.inputs.clone(), self.budget.clone())
                .map_err(|e| e.to_string())?,
        );
        self.attach_pyramid(&built, &source, source_key, key, drv_file);
        Ok(built)
    }

    fn attach_pyramid(
        &self,
        built: &ProcessedSignal,
        source: &Arc<dyn RecordingSource>,
        source_key: &str,
        key: &[String],
        drv_file: Option<(&Path, &str)>,
    ) {
        // Attach a resumable mmapped pyramid (for named derived chains on disk, at `FILE_BASE`) or
        // an in-memory pyramid (for anonymous / wasm / synthetic chains)
        // (In the browser there are no files: the source's key names none)
        #[cfg(target_family = "wasm")]
        let _ = source_key;
        let info = source.info();
        let rows = built.out_channels().len();
        let sig = chain_signature(key);
        // In use before they are opened: another recording opened now does not delete them
        #[cfg(not(target_family = "wasm"))]
        let files = drv_file.zip(self.drv_cache.as_ref()).map(|((rec_path, drv_id), cache)| {
            (cache, cache.using(&dspk::view::drv_pyramid_path(rec_path, source_key, drv_id)))
        });
        #[cfg(not(target_family = "wasm"))]
        let pyramid = match drv_file {
            Some((rec_path, drv_id)) => {
                let id = PyramidIdentity::of(rec_path, source_key, source.as_ref()).map(|mut id| {
                    id.channels = rows;
                    id.with_signature(sig)
                });
                match id.and_then(|id| Pyramid::open_or_create_drv(rec_path, source_key, drv_id, &id, FILE_BASE)) {
                    Ok(p) => Some(Arc::new(p)),
                    Err(e) => {
                        tracing::warn!("derived pyramid for {drv_id}: {e}; using in-memory pyramid");
                        Pyramid::in_memory_shape(rows, info.samples, info.sample_rate_hz(), SUMMARY_BUCKET)
                            .ok()
                            .map(Arc::new)
                    }
                }
            }
            None => {
                Pyramid::in_memory_shape(rows, info.samples, info.sample_rate_hz(), SUMMARY_BUCKET).ok().map(Arc::new)
            }
        };
        // In a browser, in memory: each view's request builds the pages nearest it
        #[cfg(target_family = "wasm")]
        let pyramid =
            Pyramid::in_memory_shape(rows, info.samples, info.sample_rate_hz(), SUMMARY_BUCKET).ok().map(Arc::new);
        if let Some(p) = pyramid {
            built.attach_pyramid(p);
        }
        // The last op's tiles: beside the pyramid's file for a named chain, else in memory
        #[cfg(not(target_family = "wasm"))]
        let tiles = drv_file.and_then(|(rec_path, drv_id)| {
            let path = dspk::view::drv_pyramid_path(rec_path, source_key, drv_id).with_extension("tiles");
            TileStore::open_file(&path, &sig, rows, info.samples, TILE_DISK_BYTES)
                .inspect_err(|e| tracing::warn!("tiles for {drv_id}: {e}; kept in memory"))
                .ok()
        });
        #[cfg(target_family = "wasm")]
        let tiles: Option<TileStore> = {
            let _ = (drv_file, sig);
            None
        };
        let tiles = tiles.unwrap_or_else(|| TileStore::in_memory(rows, info.samples, TILE_MEMORY_BYTES));
        built.attach_tiles(Arc::new(tiles));
        #[cfg(not(target_family = "wasm"))]
        if let Some((cache, files)) = files {
            let made = files.opened();
            built.hold_files(files);
            if made {
                cache.prune();
            }
        }
    }

    /// `source` read through the RAM cache: one wrapper per source, kept (the same object for every
    /// chain, so their uploaded windows are shared).
    fn cached_source(&self, source: Arc<dyn RecordingSource>, source_key: &str) -> Arc<dyn RecordingSource> {
        let ptr = Arc::as_ptr(&source) as *const () as usize;
        let mut cached = lock(&self.cached);
        if let Some((_, _, c)) = cached.iter().find(|(k, p, _)| k == source_key && *p == ptr) {
            return c.clone();
        }
        let c: Arc<dyn RecordingSource> =
            Arc::new(CachedSource::new(source, format!("chains:{}:raw:{source_key}:{ptr}", self.id)));
        cached.retain(|(k, _, _)| k != source_key);
        cached.push((source_key.to_string(), ptr, c.clone()));
        c
    }

    /// Keeps a whitening fitted for the chain up to it ([`FitJob::key`]).
    pub fn put_fit(&self, key: String, whitening: SpatialWhitening) {
        lock(&self.fitted).insert(key, whitening);
    }

    /// The signal of `ops` (pipeline nodes as JSON, in order) over `channels` (none = all) of
    /// `source`: what `dspk serve` and a browser's engine make for a view a page asks for. A
    /// whitening is fitted now (seconds), except in a browser, which cannot wait for its GPU.
    pub fn make(
        &self,
        raw: Arc<dyn SignalBackend>,
        source: Arc<dyn RecordingSource>,
        channels: &[usize],
        ops: &[String],
    ) -> Result<Arc<ProcessedSignal>, String> {
        let nodes: Vec<crate::Node> = ops
            .iter()
            .map(|op| serde_json::from_str(op).map_err(|e| format!("an op that is not a pipeline node: {e}")))
            .collect::<Result<_, _>>()?;
        let group: Vec<usize> =
            if channels.is_empty() { (0..source.info().channel_count()).collect() } else { channels.to_vec() };
        let plan = view_plan(&nodes.iter().collect::<Vec<_>>(), group, &self.base_dir)?;
        let source_key = {
            let n = source.info().name.as_str();
            if n.is_empty() { "main" } else { n }
        };
        let drv_id =
            self.recording_path.as_ref().map(|_| signature_id(&chain_signature(&chain_key(source_key, &plan))));
        let signal = loop {
            let made = match (&self.recording_path, &drv_id) {
                (Some(rec), Some(id)) => {
                    self.signal_for_drv(id, Some(rec.as_path()), raw.clone(), source.clone(), source_key, &plan)?
                }
                _ => self.signal(raw.clone(), source.clone(), source_key, &plan)?,
            };
            match made {
                Made::Ready(signal) => break signal,
                Made::NeedsFit(job) => {
                    if cfg!(target_family = "wasm") {
                        return Err(
                            "whitening is fitted on a server or in the desktop app, not in a browser yet".into()
                        );
                    }
                    let fitted = job.run()?;
                    self.put_fit(job.key, fitted);
                }
            }
        };
        // Keep at most `ANON_DRV_KEPT` slots in `by_drv` for anonymous server requests too
        if let Some(id) = &drv_id {
            let mut by_drv = lock(&self.by_drv);
            if by_drv.len() > ANON_DRV_KEPT {
                let drop_key = by_drv.keys().find(|k| *k != id).cloned();
                if let Some(k) = drop_key {
                    by_drv.remove(&k);
                }
            }
        }
        let mut asked = lock(&self.asked);
        asked.retain(|(k, _)| k.0 != channels || k.1 != ops);
        if asked.len() >= CHAINS_KEPT {
            asked.remove(0);
        }
        asked.push(((channels.to_vec(), ops.to_vec()), signal.clone()));
        Ok(signal)
    }

    /// Forgets the chains kept (a batch job takes the GPU: their device memory goes with them).
    /// Fitted whitenings are kept (they are small and slow to fit again).
    pub fn clear(&self) {
        lock(&self.by_drv).clear();
        lock(&self.made).clear();
        lock(&self.asked).clear();
        self.inputs.clear();
    }

    /// Makes `view` of the chain of `ops` over `channels` ([`Self::make`]) ready without
    /// blocking on the device; nothing to do for a chain not made here.
    pub async fn warm(&self, channels: &[usize], ops: &[String], view: &View) -> dspk_ops::base::DspResult<()> {
        let signal = lock(&self.asked).iter().find(|(k, _)| k.0 == channels && k.1 == ops).map(|(_, s)| s.clone());
        match signal {
            Some(signal) => signal.warm_view_async(view).await,
            None => Ok(()),
        }
    }
}

/// A chain's key: its source and the channels it reads, then each step's key.
fn chain_key(source_key: &str, plan: &ViewPlan) -> Vec<String> {
    let mut key = vec![format!("{source_key}|{:?}", plan.group)];
    key.extend(plan.steps.iter().map(|(k, _)| k.clone()));
    key
}

/// Canonical 32-byte SHA-256 signature of a chain key (source, channels, and each step's key, which
/// holds its op's version): what the overviews and tiles on disk are matched by.
fn chain_signature(key: &[String]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in key {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

/// Bytes of a signature in a [`signature_id`].
pub(super) const SIGNATURE_ID_BYTES: usize = 8;

/// The id of a chain known only by its signature (one a page asks for), as its files are named.
pub(super) fn signature_id(signature: &[u8; 32]) -> String {
    signature[..SIGNATURE_ID_BYTES].iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Node;
    use crate::chain::step_key_at;

    fn nodes() -> Vec<Node> {
        [r#"{"op": "car"}"#, r#"{"op": "iir", "band": "highpass", "cutoff": [300.0]}"#]
            .map(|json| serde_json::from_str(json).unwrap())
            .to_vec()
    }

    /// The key of the chain a view plans of `nodes` over two channels.
    fn key(nodes: &[Node]) -> Vec<String> {
        let plan = view_plan(&nodes.iter().collect::<Vec<_>>(), vec![0, 1], Path::new("")).unwrap();
        chain_key("main", &plan)
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_servers_chain_keeps_its_files_while_it_lives() {
        let dir = std::env::temp_dir().join(format!("dspk-served-drv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rec = dir.join("r.bin");
        std::fs::write(&rec, b"stored").unwrap();
        let data: Vec<f32> = (0..2 * 6000).map(|i| (i % 97) as f32).collect();
        let source: Arc<dyn RecordingSource> =
            Arc::new(dspk_ops::base::MemoryRecording::new("r", data, 2, 1000.0).unwrap());
        let raw: Arc<dyn SignalBackend> = Arc::new(dspk::view::LocalSignal::open(source.clone(), None).unwrap());
        // No room at all: only what is in use stays
        let cache = DrvCache::new(0);
        let chains = ProcessedChains::for_recording(&rec).with_drv_cache(cache.clone());
        let signal = chains.make(raw, source, &[], &[r#"{"op": "scale", "alpha": 2.0}"#.to_string()]).unwrap();
        let drv = dspk::view::cache_dir(&rec).join("drv");
        let files = || std::fs::read_dir(&drv).unwrap().count();
        assert_eq!(files(), 2, "an overview and tiles");
        cache.prune();
        drop(chains);
        cache.prune();
        assert_eq!(files(), 2, "a view still has the signal");
        drop(signal);
        assert!(cache.prune() > 0);
        assert_eq!(files(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_signature_on_disk_follows_the_ops_versions() {
        let filter = nodes()[1].clone();
        let now = key(&nodes());
        assert_eq!(chain_signature(&now), chain_signature(&key(&nodes())), "the same chain");
        assert_eq!(now[2], step_key_at(&filter, filter.version()));
        let mut raised = now.clone();
        raised[2] = step_key_at(&filter, filter.version() + 1);
        assert_ne!(chain_signature(&now), chain_signature(&raised), "a filter whose numbers changed");
        assert_ne!(chain_signature(&now), chain_signature(&key(&nodes()[..1])));
    }
}
