//! Pass 2: the universal templates, predefined or learned from the recording's clips.

use cubecl::prelude::Client;
use cubecl::server::Handle;
use dspk_ops::base::progress::Stages;
use dspk_ops::base::{ChunkSchedule, DspError, DspResult, HaloWindow};
use dspk_ops::core::buffer;
use dspk_ops::stages::windows::DeviceWindows;

use super::plan::{RunPlan, learning_stride};
use super::{STAGE_CLIPS, STAGE_TEMPLATES};
use crate::templates::{MAX_CLIPS, UniversalTemplates, extract_clips, learn_universal_templates_with_progress};

/// The plan's templates, else Kilosort4's from the hub.
pub(super) fn predefined_templates(plan: &RunPlan) -> DspResult<UniversalTemplates> {
    if let Some(templates) = &plan.templates {
        return Ok(templates.clone());
    }
    #[cfg(feature = "hub")]
    {
        // Downloaded from upstream's location and checked by SHA-256 (dspk-hub catalog)
        let path = dspk_synapse::catalog::pull(dspk_synapse::catalog::KILOSORT4_WTEMP)
            .map_err(|e| DspError::Io(e.to_string()))?;
        UniversalTemplates::from_npz(&path)
    }
    #[cfg(not(feature = "hub"))]
    Err(DspError::InvalidConfig(
        "templates_from_data is off: pass predefined templates (RunPlan::templates, e.g. UniversalTemplates::from_npz) or enable the `hub` feature".into(),
    ))
}

/// Universal templates learned from the clips of `device`'s windows: every `nskip`-th window, more
/// if too few clips (`report`: progress as the clips and templates stages; off when learning again
/// on drift-corrected windows).
pub(super) fn learn_from_windows(
    client: &Client,
    device: &mut DeviceWindows<'_>,
    schedule: &ChunkSchedule,
    channels: usize,
    plan: &RunPlan,
    stages: &Stages<'_>,
    report: bool,
) -> DspResult<UniversalTemplates> {
    let ks = &plan.config;
    let say = |name: &str, done: u64, total: u64| {
        if report {
            stages.report(name, done, total);
        }
    };
    let clip_opts = ks.clip_options();
    let stride = learning_stride(ks.nskip);
    let (mut learning, mut rest) = (Vec::new(), Vec::new());
    for (i, window) in schedule.windows().iter().enumerate() {
        if i % stride == 0 { &mut learning } else { &mut rest }.push(window.clone());
    }
    let mut clips = Vec::new();
    // Clips are found on the host: the only full-window download, on learning windows only
    let collect = |prepared: &Handle, window: &HaloWindow, clips: &mut Vec<f32>| {
        // The prepared buffer is sized for the longest window: read only this window's part
        let x = buffer::download_prefix::<f32>(client, prepared.clone(), channels * window.read_len());
        extract_clips(&x, channels, window.read_len(), &clip_opts, clips);
        clips.len() / ks.nt
    };
    let mut scanned = 0u64;
    let planned = learning.len() as u64;
    // The total the last report used: the stage is closed explicitly only if it stopped short
    let mut reported_total = planned;
    say(STAGE_CLIPS, 0, planned);
    device.for_each_while(&learning, |window, prepared| {
        let more = collect(prepared, window, &mut clips) < MAX_CLIPS;
        scanned += 1;
        say(STAGE_CLIPS, scanned, planned);
        Ok(more)
    })?;
    // Too few clips at this stride: scan the other windows until there are enough
    let needed = plan.learn.n_templates.max(plan.learn.n_pcs);
    if clips.len() / ks.nt < needed {
        let extended = planned + rest.len() as u64;
        reported_total = extended;
        device.for_each_while(&rest, |window, prepared| {
            let more = collect(prepared, window, &mut clips) < needed;
            scanned += 1;
            say(STAGE_CLIPS, scanned, extended);
            Ok(more)
        })?;
    }
    // Stopped early (enough clips): end the stage at what was scanned
    if scanned < reported_total {
        say(STAGE_CLIPS, scanned, scanned);
    }
    learn_universal_templates_with_progress(client, &clips, ks.nt, &plan.learn, &mut |done, total| {
        say(STAGE_TEMPLATES, done, total)
    })
}
