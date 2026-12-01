//! Compute runtime choice from Python (`dspk.runtime`: `available`, `current`, `set`).
//!
//! One rule for every native call: an explicit `runtime=` argument, else the runtime chosen with
//! `dspk.runtime.set(...)`, else `DSPK_RUNTIME`, else the first compiled-in runtime (GPUs first).

use std::collections::HashMap;
use std::sync::Mutex;

use dspk_ops::autotune::{AutotuneOptions, DEFAULT_CHANNELS, DEFAULT_SAMPLES};
use dspk_ops::base::ComputeTarget;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

/// The runtime chosen with `set`, if any.
static SELECTED: Mutex<Option<ComputeTarget>> = Mutex::new(None);

fn parse(name: &str) -> PyResult<ComputeTarget> {
    ComputeTarget::parse(name).and_then(ComputeTarget::checked).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The runtime a call uses: `explicit` if given, else the chosen one, else the default.
pub fn target(explicit: Option<&str>) -> PyResult<ComputeTarget> {
    if let Some(name) = explicit {
        return parse(name);
    }
    if let Some(selected) = *SELECTED.lock().expect("runtime selection lock") {
        return Ok(selected);
    }
    ComputeTarget::from_env().map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A client for `target`'s default device, or a message saying why it could not be opened.
///
/// CubeCL panics (on its device thread, then on ours) when a compiled-in runtime has no device,
/// e.g. wgpu on a machine without a GPU or Vulkan driver. The panic is caught here so Python gets
/// an ordinary `RuntimeError` that names the runtime and the way out, not a `PanicException`.
pub fn open_client(target: ComputeTarget) -> Result<cubecl::prelude::Client, String> {
    let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| target.client()));
    match opened {
        Ok(Ok(client)) => Ok(client),
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => {
            let others: Vec<&str> = available().into_iter().filter(|n| *n != target.name()).collect();
            Err(format!(
                "could not open a {name} device (no GPU or driver for it on this machine?); choose another runtime with \
                 dspk.runtime.set(...) or runtime=... (compiled in: {others})",
                name = target.name(),
                others = if others.is_empty() { "none other".to_string() } else { others.join(", ") },
            ))
        }
    }
}

/// Names of the runtimes compiled into this build, in preference order (GPUs first).
///
/// Returns
/// -------
/// list of str
///     Runtime names, such as `["cuda", "wgpu", "cpu"]`.
///
/// Examples
/// --------
/// >>> import dspk
/// >>> names = dspk.runtime.available()
#[gen_stub_pyfunction(module = "dspk._native.runtime")]
#[pyfunction]
pub fn available() -> Vec<&'static str> {
    ComputeTarget::available().into_iter().map(ComputeTarget::name).collect()
}

/// The runtime calls use when they are not given `runtime=`.
///
/// The one chosen with `set`, else the `DSPK_RUNTIME` environment variable, else the first of
/// `available()`.
///
/// Returns
/// -------
/// str
///     A runtime name.
///
/// Raises
/// ------
/// ValueError
///     When `DSPK_RUNTIME` names a runtime that is unknown or not compiled in.
#[gen_stub_pyfunction(module = "dspk._native.runtime")]
#[pyfunction]
pub fn current() -> PyResult<&'static str> {
    Ok(target(None)?.name())
}

/// Chooses the runtime of every later call that is not given `runtime=`.
///
/// Parameters
/// ----------
/// name : str or None
///     A runtime from `available()` (`"cuda"`, `"hip"`, `"wgpu"`, `"cpu"`), or `None` to go back
///     to the default (`DSPK_RUNTIME`, else the first available).
///
/// Raises
/// ------
/// ValueError
///     When `name` is unknown or not compiled into this build.
///
/// Examples
/// --------
/// >>> import dspk
/// >>> dspk.runtime.set("cpu")
/// >>> dspk.runtime.current()
/// 'cpu'
/// >>> dspk.runtime.set(None)
#[gen_stub_pyfunction(module = "dspk._native.runtime")]
#[pyfunction]
#[pyo3(signature = (name))]
pub fn set(name: Option<&str>) -> PyResult<()> {
    let chosen = name.map(parse).transpose()?;
    *SELECTED.lock().expect("runtime selection lock") = chosen;
    Ok(())
}

/// Tunes the operations on this machine's devices ahead of time, and compiles their kernels.
///
/// An operation benchmarks its kernels the first time it meets a device and problem size, which can
/// stall a first run. This does that work now, over a grid of common sizes, and saves the results
/// for every later process. A size off the grid still tunes when it is first met.
///
/// Parameters
/// ----------
/// runtime : str, optional
///     One runtime to tune; by default every runtime compiled in that can open a device here.
/// channels : list of int, default `[32, 64, 128, 384]`
///     Channel counts to tune.
/// samples : list of int, default `[8192, 32768, 131072, 524288]`
///     Samples per channel to tune.
///
/// Returns
/// -------
/// dict
///     Per runtime tuned, `{"sizes": int, "seconds": float}`.
///
/// Raises
/// ------
/// ValueError
///     When `runtime` is not one of this build's runtimes.
///
/// Examples
/// --------
/// >>> import dspk
/// >>> dspk.runtime.autotune(channels=[4], samples=[512], runtime="cpu")  # doctest: +SKIP
#[gen_stub_pyfunction(module = "dspk._native.runtime")]
#[pyfunction]
#[pyo3(signature = (runtime=None, channels=DEFAULT_CHANNELS.to_vec(), samples=DEFAULT_SAMPLES.to_vec()))]
pub fn autotune(
    py: Python<'_>,
    runtime: Option<&str>,
    channels: Vec<usize>,
    samples: Vec<usize>,
) -> PyResult<HashMap<String, HashMap<String, f64>>> {
    let targets: Vec<ComputeTarget> = match runtime {
        Some(name) => vec![parse(name)?],
        None => available().into_iter().filter_map(|n| parse(n).ok()).collect(),
    };
    let options = AutotuneOptions { channels, samples, ..Default::default() };
    let mut results = HashMap::new();
    for target in targets {
        let Ok(client) = open_client(target) else {
            if runtime.is_some() {
                return Err(PyValueError::new_err(format!("could not open a {} device", target.name())));
            }
            continue;
        };
        let summary = py
            .detach(|| dspk_ops::autotune::autotune(&client, &options, |_, _| {}))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        results.insert(
            target.name().to_string(),
            HashMap::from([("sizes".to_string(), summary.sizes as f64), ("seconds".to_string(), summary.seconds)]),
        );
    }
    Ok(results)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(autotune, m)?)?;
    m.add_function(wrap_pyfunction!(available, m)?)?;
    m.add_function(wrap_pyfunction!(current, m)?)?;
    m.add_function(wrap_pyfunction!(set, m)?)?;
    Ok(())
}
