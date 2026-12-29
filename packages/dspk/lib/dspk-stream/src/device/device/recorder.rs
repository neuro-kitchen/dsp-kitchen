//! A source's raw data written while a run records ([`RawRecorder`]), and what is left to do after
//! it ([`Finalize`]).

use super::*;

/// Hot-path raw recorder for one source: either flat sequential `raw.bin` finalized to compressed
/// `raw.zarr` at session end, or direct inline Zarr chunks.
pub(super) enum RawRecorder {
    Bin { writer: RawBinWriter, zarr_path: PathBuf, zarr_options: ZarrOptions, delete_bin: bool, overwrite_zarr: bool },
    Zarr(LiveZarrWriter),
}

impl RawRecorder {
    pub(super) fn push(&mut self, block: &LiveBlock) -> DspResult<()> {
        match self {
            RawRecorder::Bin { writer, .. } => writer.push(block),
            RawRecorder::Zarr(writer) => writer.push(block),
        }
    }

    pub(super) fn stored_samples(&self) -> u64 {
        match self {
            RawRecorder::Bin { writer, .. } => writer.stored_samples(),
            RawRecorder::Zarr(writer) => writer.stored_samples(),
        }
    }

    /// Closes the store (fast: the last bytes flushed); a `raw.bin` still to become `raw.zarr` is
    /// returned as a job for after Stop has answered.
    pub(super) fn close(self) -> DspResult<(u64, Option<Finalize>)> {
        match self {
            RawRecorder::Zarr(writer) => Ok((writer.finish()?, None)),
            RawRecorder::Bin { writer, zarr_path, zarr_options, delete_bin, overwrite_zarr } => {
                let bin_path = writer.path().to_path_buf();
                let layout = writer.layout().clone();
                let samples = writer.finish()?;
                Ok((samples, Some(Finalize { bin_path, zarr_path, layout, zarr_options, delete_bin, overwrite_zarr })))
            }
        }
    }
}

/// A recording's `raw.bin` to write as `raw.zarr` (and check, and maybe delete), after the run.
pub(super) struct Finalize {
    bin_path: PathBuf,
    zarr_path: PathBuf,
    layout: LiveLayout,
    zarr_options: ZarrOptions,
    delete_bin: bool,
    overwrite_zarr: bool,
}

impl Finalize {
    /// Writes it, and says so in the session log.
    pub(super) fn run(self, log: &Mutex<Option<SessionLog>>) -> DspResult<()> {
        let report = finalize_bin_to_zarr(
            &self.bin_path,
            &self.zarr_path,
            &self.layout,
            &self.zarr_options,
            self.delete_bin,
            self.overwrite_zarr,
        )?;
        if let Some(session_log) = lock(log).as_mut() {
            let _ = session_log.log(
                "finalized",
                json!({
                    "source": self.layout.name,
                    "samples": report.samples,
                    "raw_bin_bytes": report.raw_bin_bytes,
                    "zarr_bytes": report.zarr_bytes,
                    "compression_ratio": report.compression_ratio,
                    "bin_deleted": report.bin_deleted,
                }),
            );
        }
        Ok(())
    }
}
