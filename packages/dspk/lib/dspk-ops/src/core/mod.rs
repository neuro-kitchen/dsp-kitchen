//! Device-side building blocks shared by every dspk-ops algorithm, from kitchen-math (kept at
//! their old paths). Runtime selection and launch geometry live in [`crate::base::compute`].
//!
//! - [`DspFloat`]: the element type kernels are generic over (kitchen-math's `DeviceFloat`).
//! - [`buffer`]: allocate, upload and download typed device buffers.
//! - [`Scratch`]: a device buffer that grows on demand and is reused across calls.
//! - [`EdgeMode`] and [`fn@read_extended`]: how stencils read samples past either end of a row.
//! - [`layout`]: transposes between channel-major and time-major buffers.
//! - [`reduce`]: per-row reductions; their kernels live in [`kernels`].

pub use kitchen_math::core::DeviceFloat as DspFloat;
pub use kitchen_math::core::{
    EdgeMode, Scratch, buffer, cast, cast_all, cast_f32, edge, kernels, layout, reduce, to_f64,
};
pub use kitchen_math::core::{read_extended, read_extended_strided};
