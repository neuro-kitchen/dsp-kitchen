//! A [`StageChain`] made ready for the device: every design computed and uploaded once, and runs
//! of pointwise stages fused.

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::chain::StageChain;
use super::stage::Stage;
use super::workspace::ChunkMode;
use crate::core::{DspFloat, buffer, cast_f32};
use crate::filter::design::OpsError;
use crate::filter::fir::gaussian::GAUSSIAN_TRUNCATE;
use crate::filter::iir::DeviceFilter;
use crate::filter::{FilterMode, PreparedFir, gaussian_kernel_1d};
use crate::math::{PointwiseRun, pointwise_op};
use crate::spatial::DeviceSpatialMatrix;

/// One step of a workspace: a stage with its design made and uploaded.
pub(super) enum Planned<F: DspFloat> {
    Stage(Stage),
    Filter {
        filter: DeviceFilter<F>,
        state: Handle,
    },
    SpatialMatrix(DeviceSpatialMatrix),
    Fir(PreparedFir),
    /// The channel order, uploaded once.
    Reorder {
        rows: Handle,
    },
    /// Consecutive pointwise stages fused into one kernel (two or more; one runs as it is).
    Pointwise(PointwiseRun),
}

/// The steps of `pipeline` for `channels` channels at `sample_rate` Hz.
pub(super) fn plan_stages<F: DspFloat>(
    client: &Client,
    pipeline: &StageChain,
    channels: usize,
    sample_rate: f64,
    mode: ChunkMode,
) -> Result<Vec<Planned<F>>, OpsError> {
    let mut plan = Vec::with_capacity(pipeline.len());
    for stage in pipeline.stages() {
        plan.push(plan_stage::<F>(client, stage, channels, sample_rate, mode)?);
    }
    Ok(fuse_pointwise(client, plan))
}

fn plan_stage<F: DspFloat>(
    client: &Client,
    stage: &Stage,
    channels: usize,
    sample_rate: f64,
    mode: ChunkMode,
) -> Result<Planned<F>, OpsError> {
    Ok(match stage {
        Stage::Filter(spec) => {
            let filter = DeviceFilter::<F>::new(client, spec, sample_rate)?;
            if mode == ChunkMode::Stateful && filter.mode() != FilterMode::Forward {
                return Err(OpsError::ForwardBackwardOnLiveStream);
            }
            let state = buffer::empty::<F>(client, channels * filter.state_len());
            Planned::Filter { filter, state }
        }
        Stage::SpatialWhitening(w) => {
            check_channels("spatial whitening", w.num_channels, channels)?;
            Planned::SpatialMatrix(DeviceSpatialMatrix::upload::<F>(client, &w.matrix, channels))
        }
        Stage::SurfaceLaplacian(lap) => {
            check_channels("the surface Laplacian", lap.num_channels, channels)?;
            Planned::SpatialMatrix(DeviceSpatialMatrix::upload::<F>(client, &lap.matrix, channels))
        }
        Stage::Fir { taps, centered, edge } => {
            assert!(!taps.is_empty(), "FIR stage without taps");
            let handle = buffer::upload(client, &cast_f32::<F>(taps));
            Planned::Fir(if *centered {
                assert!(taps.len() % 2 == 1, "centered FIR needs an odd number of taps, got {}", taps.len());
                PreparedFir::centered::<F>(client, handle, taps.len() / 2, *edge)
            } else {
                PreparedFir::causal::<F>(client, handle, taps.len(), *edge)
            })
        }
        Stage::GaussianSmooth { sigma_samples, edge } => {
            let (taps, radius) = gaussian_kernel_1d(*sigma_samples, GAUSSIAN_TRUNCATE);
            let handle = buffer::upload(client, &cast_f32::<F>(&taps));
            Planned::Fir(PreparedFir::centered::<F>(client, handle, radius, *edge))
        }
        Stage::ReorderChannels { order } => {
            let mut seen = vec![false; channels];
            let once = order.iter().all(|&c| c < channels && !std::mem::replace(&mut seen[c], true));
            if !once || order.len() != channels {
                return Err(OpsError::InvalidChannelOrder(format!(
                    "{order:?} is not an order of {channels} channels (each once)"
                )));
            }
            let rows: Vec<u32> = order.iter().map(|&c| c as u32).collect();
            Planned::Reorder { rows: buffer::upload(client, &rows) }
        }
        other => Planned::Stage(other.clone()),
    })
}

fn check_channels(stage: &'static str, expected: usize, actual: usize) -> Result<(), OpsError> {
    if expected != actual {
        return Err(OpsError::SpatialChannelMismatch { stage, expected, actual });
    }
    Ok(())
}

/// Runs of two or more pointwise stages become one kernel (each sample read and written once for
/// the run instead of once per stage).
fn fuse_pointwise<F: DspFloat>(client: &Client, plan: Vec<Planned<F>>) -> Vec<Planned<F>> {
    let mut fused = Vec::with_capacity(plan.len());
    let mut run: Vec<Stage> = Vec::new();
    for planned in plan {
        match planned {
            Planned::Stage(stage) if pointwise_op(&stage).is_some() => run.push(stage),
            other => {
                push_run(client, &mut run, &mut fused);
                fused.push(other);
            }
        }
    }
    push_run(client, &mut run, &mut fused);
    fused
}

/// Moves the pointwise stages of `run` to `fused`: as one kernel from two on.
fn push_run<F: DspFloat>(client: &Client, run: &mut Vec<Stage>, fused: &mut Vec<Planned<F>>) {
    if run.len() >= 2 {
        let ops: Vec<(u32, f64, f64)> = run.iter().filter_map(pointwise_op).collect();
        fused.push(Planned::Pointwise(PointwiseRun::upload::<F>(client, &ops)));
        run.clear();
    } else {
        fused.extend(run.drain(..).map(Planned::Stage));
    }
}
