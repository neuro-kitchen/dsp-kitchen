//! Common average reference: the mean over channels subtracted at every sample. The median one is
//! in [`super::common_median`].

use crate::base::compute::tune::{size_class, tune_id};
use crate::base::compute::{LaunchGeometry, vector_width, vector_widths};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::tune::{LocalTuner, Tunable, TunableSet, local_tuner};

pub use super::common_median::{
    CmrKernel, common_median_bitonic_kernel, common_median_kernel, common_median_vector_kernel,
    common_median_vector_unaligned_kernel, execute_common_median, execute_common_median_with,
};
pub use super::kernels::{direct_car_kernel, direct_car_vector_kernel, direct_car_vector_unaligned_kernel};
use crate::core::{DspFloat, buffer};
/// Versions of the `car` op's numbers ([`crate::versions`]).
pub const VERSIONS: &[crate::versions::OpVersion] = crate::versions::FIRST;

/// High-level host dispatcher for direct, single-pass Common Average Referencing (CAR).
/// Computes and subtracts the common average directly in VRAM without auxiliary buffers, with the
/// faster of [`CarKernel`]'s choices for this device (same output).
pub fn execute_direct_car<F: DspFloat>(
    client: &Client,
    input: &Handle,
    output: &Handle,
    channels: usize,
    samples: usize,
) {
    execute_direct_car_with::<F>(client, input, output, channels, samples, None);
}

/// Which common-average kernel runs (both give the same output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarKernel {
    /// One unit per sample ([`direct_car_kernel`]).
    Direct,
    /// `width` consecutive samples per unit ([`direct_car_vector_kernel`]; SIMD on the CPU
    /// runtime). Runs the widest width up to `width` that the runtime offers (else `Direct`); when
    /// it does not divide the sample count, [`direct_car_vector_unaligned_kernel`] (lane by lane
    /// loads and stores).
    Vectorized { width: usize },
}

/// [`execute_direct_car`] with a fixed kernel (`None` = autotuned); for tests and benchmarks.
pub fn execute_direct_car_with<F: DspFloat>(
    client: &Client,
    input: &Handle,
    output: &Handle,
    channels: usize,
    samples: usize,
    kernel: Option<CarKernel>,
) {
    if channels == 0 || samples == 0 {
        return;
    }
    let inputs =
        ReferenceInputs { client: client.clone(), input: input.clone(), output: output.clone(), channels, samples };
    match kernel {
        Some(kernel) => inputs.run_car::<F>(kernel),
        None => tuned_car::<F>(inputs),
    }
}

/// One common-average or common-median call (cloned per autotune candidate).
#[derive(Clone)]
pub(super) struct ReferenceInputs {
    pub(super) client: Client,
    pub(super) input: Handle,
    pub(super) output: Handle,
    pub(super) channels: usize,
    pub(super) samples: usize,
}

impl ReferenceInputs {
    fn run_car<F: DspFloat>(&self, kernel: CarKernel) {
        let client = &self.client;
        let total = self.channels * self.samples;
        let width = match kernel {
            CarKernel::Vectorized { width } => vector_width::<F>(client, width),
            CarKernel::Direct => None,
        };
        // SAFETY: both buffers hold `channels · samples` values of `F`
        let (input, output) = unsafe {
            (
                BufferArg::from_raw_parts(self.input.clone(), total),
                BufferArg::from_raw_parts(self.output.clone(), total),
            )
        };
        match width {
            None => {
                let geom = LaunchGeometry::per_sample(client, self.samples);
                direct_car_kernel::launch::<F>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    input,
                    output,
                    self.channels as u32,
                    self.samples as u32,
                )
            }
            Some(width) if self.samples % width == 0 => {
                let vectors = self.samples / width;
                let geom = LaunchGeometry::elementwise(client, vectors);
                direct_car_vector_kernel::launch::<F>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    width,
                    input,
                    output,
                    self.channels as u32,
                    vectors as u32,
                )
            }
            Some(width) => {
                let units = self.samples.div_ceil(width);
                let geom = LaunchGeometry::elementwise(client, units);
                direct_car_vector_unaligned_kernel::launch::<F>(
                    client,
                    geom.cube_count,
                    geom.cube_dim,
                    width,
                    input,
                    output,
                    self.channels as u32,
                    self.samples as u32,
                    units as u32,
                )
            }
        }
    }
}

/// [`ReferenceInputs::run_car`] with the kernel CubeCL's autotuner found fastest for this device,
/// element type and size. Benchmarks write to a scratch output.
fn tuned_car<F: DspFloat>(inputs: ReferenceInputs) {
    static TUNER: LocalTuner<String, String> = local_tuner!("common-average-v2");
    let client = inputs.client.clone();
    let id = tune_id(&client);
    let widths = vector_widths::<F>(&client);
    let set = TUNER.init(&id, move || {
        let key = |p: &ReferenceInputs| {
            format!(
                "{}-c{}-t{}-a{}",
                F::type_name(),
                size_class(p.channels),
                size_class(p.samples),
                p.samples.trailing_zeros().min(4)
            )
        };
        let scratch = |_: &String, p: &ReferenceInputs| ReferenceInputs {
            output: buffer::empty::<F>(&p.client, p.channels * p.samples),
            ..p.clone()
        };
        let set: TunableSet<String, ReferenceInputs, ()> = TunableSet::new(key, scratch);
        let kernels =
            std::iter::once(CarKernel::Direct).chain(widths.iter().map(|&width| CarKernel::Vectorized { width }));
        kernels.fold(set, |set, kernel| {
            set.with(Tunable::new(&format!("{kernel:?}"), move |p: ReferenceInputs| {
                p.run_car::<F>(kernel);
                Ok::<_, String>(())
            }))
        })
    });
    TUNER.execute(&id, &client, set, inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::buffer;

    /// The vectorized common average is bit-identical to `Direct` (sample counts every width
    /// divides, some, none).
    fn averages(client: &Client) {
        for (channels, samples) in [(1usize, 300usize), (5, 304), (37, 301), (384, 304)] {
            let x: Vec<f32> = (0..channels * samples).map(|i| ((i * 7919) % 211) as f32 * 0.37 - 40.0).collect();
            let input = buffer::upload(client, &x);
            let run = |kernel| {
                let out = buffer::empty::<f32>(client, x.len());
                execute_direct_car_with::<f32>(client, &input, &out, channels, samples, Some(kernel));
                buffer::download::<f32>(client, out)
            };
            let direct = run(CarKernel::Direct);
            for width in [2usize, 4, 16] {
                assert_eq!(
                    run(CarKernel::Vectorized { width }),
                    direct,
                    "{} {channels} ch {samples} samples width {width}",
                    client.name()
                );
            }
        }
    }
    runtime_test!(test_common_average_vectorized_matches_direct, averages);
}
