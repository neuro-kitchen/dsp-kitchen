//! Which compute backend runs the DSP kernels: kitchen-compute's [`ComputeTarget`], under dspk's
//! names.
//!
//! [`ComputeTarget`] is the one name for a backend across the workspace: the CLI flag, Python
//! argument, app setting and the `DSPK_BACKEND` environment variable (the older `DSPK_RUNTIME`
//! still read) all resolve to it. Choosing a target needs no GPU libraries; running work on it is
//! [`crate::base::compute`] (the `compute` feature). Which targets can run depends on the enabled
//! backend features (`wgpu`, `cpu`, `cuda`, `hip`) and, for CUDA and HIP, on the system's driver.
//!
//! kitchen-compute reads its variables under a project prefix; dspk's (`DSPK`) is set when the
//! program loads (below), so `DSPK_BACKEND` works before any front end calls [`init`].

/// A lost GPU and the CPU in its place (kitchen-compute's).
pub use kitchen_compute::lost;
/// Byte sizes and the GPU's real memory (kitchen-compute's).
pub use kitchen_compute::memory as device_memory;
pub use kitchen_compute::{ComputeError, ComputeTarget, with_target};

/// Environment variable that picks the backend ([`ComputeTarget::from_env`]): `wgpu`, `cpu`,
/// `cuda` or `hip`. `DSPK_RUNTIME`, its older name, is still read when it is not set.
pub const RUNTIME_ENV: &str = "DSPK_BACKEND";

/// Environment variable that limits the backends tests run on ([`ComputeTarget::for_tests`]):
/// comma-separated names, e.g. `cpu` on a CI machine that has CUDA compiled in but no GPU.
/// `DSPK_TEST_RUNTIMES`, its older name, is still read.
pub const TEST_RUNTIMES_ENV: &str = "DSPK_TEST_BACKENDS";

/// dspk's prefix of kitchen-compute's environment variables.
pub const ENV_PREFIX: &str = "DSPK";

/// Sets dspk's environment prefix in kitchen-compute (`DSPK_BACKEND`, `DSPK_CACHE_DIR`, …).
/// Done when the program loads; front ends may call it again, harmlessly.
pub fn init() {
    kitchen_compute::set_env_prefix(ENV_PREFIX);
}

// Before `main`, as a C++ static constructor: tests, the Python module and every program read
// `DSPK_*` without having to call `init` first.
#[cfg(not(target_family = "wasm"))]
#[used]
#[cfg_attr(
    any(target_os = "linux", target_os = "android", target_os = "freebsd"),
    unsafe(link_section = ".init_array")
)]
#[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(windows, unsafe(link_section = ".CRT$XCU"))]
static SET_PREFIX_AT_LOAD: extern "C" fn() = {
    extern "C" fn set_prefix() {
        init();
    }
    set_prefix
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dspk_names_the_variables() {
        assert_eq!(kitchen_compute::env_prefix(), ENV_PREFIX, "set when the program loaded");
        assert_eq!(kitchen_compute::env_name("BACKEND"), RUNTIME_ENV);
        assert_eq!(ComputeTarget::parse("ROCm").unwrap(), ComputeTarget::Hip);
        for target in ComputeTarget::ALL.into_iter().filter(|t| !t.is_available()) {
            assert!(matches!(target.checked(), Err(ComputeError::Unavailable(..))));
        }
    }
}
