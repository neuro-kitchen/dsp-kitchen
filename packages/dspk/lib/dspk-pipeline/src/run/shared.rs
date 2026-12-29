//! What the three executors (one chain, branches, crossings) do the same way.

use super::*;
use dspk_ops::base::{RecordingInfo, SignalUnit};

/// The device `spec` runs on: the one it names, else the environment's.
pub(super) fn runtime_target(spec: &PipelineSpec) -> Result<ComputeTarget, PipelineError> {
    match &spec.execution.runtime {
        Some(name) => ComputeTarget::parse(name).and_then(ComputeTarget::checked),
        None => ComputeTarget::from_env(),
    }
    .map_err(|e| PipelineError::Compute(e.to_string()))
}

/// A workspace of `pipeline` over `channels` (`capacity` samples a window). `stored`: the
/// recording whose stored values it receives and scales (`None`: scaled values, or another
/// workspace's output).
pub(super) fn make_workspace(
    target: ComputeTarget,
    pipeline: StageChain,
    mode: ExecutedMode,
    channels: &[usize],
    capacity: usize,
    sample_rate: f64,
    stored: Option<&RecordingInfo>,
) -> Result<ChainWorkspace<f32>, PipelineError> {
    let client = target.client().map_err(|e| PipelineError::Compute(e.to_string()))?;
    let nch = channels.len();
    let mut workspace = match mode {
        ExecutedMode::Stream => ChainWorkspace::<f32>::new_stateful(client, pipeline, nch, capacity, sample_rate),
        ExecutedMode::Windows { .. } => ChainWorkspace::<f32>::new(client, pipeline, nch, capacity, sample_rate),
    }
    .map_err(|e| PipelineError::Invalid(e.to_string()))?;
    if let Some(info) = stored {
        let gains: Vec<f32> = channels.iter().map(|&c| info.channels[c].gain).collect();
        let offsets: Vec<f32> = channels.iter().map(|&c| info.channels[c].offset).collect();
        workspace.set_stored_scaling(&gains, &offsets);
    }
    Ok(workspace)
}

/// The rows of `keep` on the device ([`gather_kept`] takes them).
pub(super) fn upload_keep(client: &Client, keep: Option<&Vec<usize>>) -> Option<Handle> {
    keep.map(|k| buffer::upload(client, &k.iter().map(|&c| c as u32).collect::<Vec<u32>>()))
}

/// The `out_nch` rows `keep` of a processed window (`nch` rows of `n` samples), gathered on the
/// device before the download; the window as it is without `keep`.
pub(super) fn gather_kept(
    client: &Client,
    window: Handle,
    keep: Option<&Handle>,
    nch: usize,
    out_nch: usize,
    n: usize,
) -> Handle {
    let Some(rows) = keep else { return window };
    let kept = buffer::empty::<f32>(client, out_nch * n);
    execute_gather_rows::<f32>(client, &window, rows, &kept, nch, out_nch, n);
    kept
}

/// Creates the folder `output` goes to.
pub(super) fn create_parent(output: &Path) -> Result<(), PipelineError> {
    match output.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => std::fs::create_dir_all(dir).map_err(|e| PipelineError::Io(format!("{}: {e}", dir.display()))),
        None => Ok(()),
    }
}

/// The writer of `output`, one row per name.
pub(super) fn open_sink(
    output: &Path,
    format: OutputFormat,
    names: &[String],
    samples: u64,
    sample_rate: f64,
    unit: &SignalUnit,
    zarr: &dspk::io::ZarrOptions,
) -> Result<Sink, PipelineError> {
    create_parent(output)?;
    match format {
        OutputFormat::Raw => {
            let file = File::create(output).map_err(|e| PipelineError::Io(format!("{}: {e}", output.display())))?;
            Ok(Sink::Raw { file: BufWriter::new(file), frames: Vec::new(), parallel: zarr.parallel })
        }
        OutputFormat::Zarr => {
            let mut w = ZarrWriter::create(output, names.len(), samples, sample_rate, unit, zarr)?;
            w.set_channel_names(names)?;
            Ok(Sink::Zarr(w))
        }
        OutputFormat::Events => unreachable!("a crossings chain writes its events itself"),
    }
}

/// Removes an unfinished output.
pub(super) fn remove_output(output: &Path, format: OutputFormat) {
    match format {
        OutputFormat::Raw => drop(std::fs::remove_file(output)),
        OutputFormat::Zarr => drop(std::fs::remove_dir_all(output)),
        OutputFormat::Events => {}
    }
}

/// Writes the parameters of a raw output beside it (the other formats hold their own).
pub(super) fn write_raw_sidecar(
    output: &Path,
    format: OutputFormat,
    channels: usize,
    samples: u64,
    sample_rate: f64,
    unit: &SignalUnit,
) -> Result<(), PipelineError> {
    if format == OutputFormat::Raw {
        let mut params = RawParams::new(channels, sample_rate, SampleFormat::F32, MemoryOrder::TimeMajor);
        params.unit = unit.clone();
        params.samples = Some(samples);
        params.write_sidecar(output)?;
    }
    Ok(())
}

/// Writes the canonical spec beside `output` ([`PROVENANCE_SUFFIX`]); gives its path.
pub(super) fn write_provenance(output: &Path, spec: &PipelineSpec) -> Result<PathBuf, PipelineError> {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(PROVENANCE_SUFFIX);
    let path = output.with_file_name(name);
    std::fs::write(&path, spec.to_json()).map_err(|e| PipelineError::Io(format!("{}: {e}", path.display())))?;
    Ok(path)
}
