//! A `script` node: your Python or Rust function (kitchen-scripts: `@dspk.op`, or `kitchen:` header
//! lines) run on the host after the device stages, window by window.
//!
//! The executor hands every processed window here before the writer ([`ScriptStage::push`]). A
//! window is held until the next one arrives, so the function sees `halo` samples of context on
//! each side (the previous window's tail, the next window's head), and only the window's own
//! samples are kept: the output equals the function on the whole recording for any function that
//! looks at most `halo` samples away (what `dspk.custom` does in Python). At the recording's ends
//! the context is what there is. Python runs in one warm worker for the whole run (imports paid
//! once); a Rust script is compiled once. Data crosses as `.npy` files in memory (`/dev/shm`).
//!
//! The function takes the signal `(channels, samples)` float32 and its parameters, and returns the
//! same shape: a transform. A parameter named `sample_rate` is the recording's (in Hz), unless the
//! node sets it. The channels it gets are the ones written (remaps after it are refused
//! by the planner).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kitchen_scripts::{PythonWorker, RustBuild, Script, Tools};
use serde_json::{Value, json};

use crate::PipelineError;

pub use crate::script_info::options;

/// The parameter filled with the recording's sample rate (Hz) when the node does not set it.
pub const SAMPLE_RATE: &str = "sample_rate";

/// How the script runs.
enum Runner {
    Python(PythonWorker),
    Rust(PathBuf),
}

/// A `script` node in a run: the script read and checked, its worker, and the windows in flight.
pub struct ScriptStage {
    script: Script,
    runner: Runner,
    params: BTreeMap<String, Value>,
    /// The input's name in the function (`x`) and its output's (`signal`).
    input: String,
    output: String,
    /// Samples of context on each side.
    halo: usize,
    channels: usize,
    /// The last `halo` samples of the window before the pending one, per channel.
    tail: Vec<Vec<f32>>,
    /// The window waiting for the next one's head, per channel.
    pending: Option<Vec<Vec<f32>>>,
}

impl ScriptStage {
    /// The script at `path` with `params`, for `channels` channels at `sample_rate` Hz in windows
    /// of at least `window` samples.
    pub fn new(
        path: &Path,
        params: &BTreeMap<String, Value>,
        channels: usize,
        sample_rate: f64,
        window: usize,
    ) -> Result<Self, PipelineError> {
        let invalid = |m: String| PipelineError::Invalid(format!("script {}: {m}", path.display()));
        let script = Script::read(path, &options()).map_err(|e| invalid(e.to_string()))?;
        if !script.problems.is_empty() {
            return Err(invalid(script.problems.join("; ")));
        }
        let interface = script.interface.clone().ok_or_else(|| {
            invalid("it declares no operation (mark the function with @dspk.op, or add `kitchen:` header lines)".into())
        })?;
        let [input] = interface.inputs.as_slice() else {
            return Err(invalid(format!("a pipeline script takes one signal; it takes {}", interface.inputs.len())));
        };
        let [output] = interface.outputs.as_slice() else {
            return Err(invalid(format!("a pipeline script gives one signal; it gives {}", interface.outputs.len())));
        };
        if output.ty.0 != "signal" {
            return Err(invalid(format!("it gives a {} (a pipeline script gives the signal)", output.ty.0)));
        }
        let known: Vec<&str> = interface.params.iter().map(|p| p.name.as_str()).collect();
        if let Some(bad) = params.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(invalid(format!("no parameter {bad:?} (it has: {})", known.join(", "))));
        }
        let mut params = params.clone();
        if known.contains(&SAMPLE_RATE) && !params.contains_key(SAMPLE_RATE) {
            params.insert(SAMPLE_RATE.to_string(), json!(sample_rate));
        }
        let m = interface.context;
        let halo = m.before.iter().chain(m.after.iter()).copied().max().unwrap_or(0);
        if halo > window {
            return Err(invalid(format!(
                "its halo ({halo} samples) is longer than a window ({window}): raise execution.chunk_samples"
            )));
        }
        let tools = Tools::for_project(path.parent().unwrap_or(Path::new(".")));
        let rust = path.extension().is_some_and(|e| e == "rs");
        let runner = match rust {
            true => Runner::Rust(RustBuild::new(&tools).build(path).map_err(|e| invalid(e))?),
            false => Runner::Python(PythonWorker::new(&tools, &options())),
        };
        Ok(Self {
            input: input.name.clone(),
            output: output.name.clone(),
            script,
            runner,
            params,
            halo,
            channels,
            tail: vec![Vec::new(); channels],
            pending: None,
        })
    }

    /// Its context on each side, in samples.
    pub fn halo(&self) -> usize {
        self.halo
    }

    /// The next processed window (`rows`: `channels` rows of the window's own samples). Gives the
    /// window before it, processed, once this one's head is known.
    pub fn push(&mut self, rows: Vec<Vec<f32>>) -> Result<Option<Vec<Vec<f32>>>, PipelineError> {
        let Some(pending) = self.pending.replace(rows) else { return Ok(None) };
        let head: Vec<Vec<f32>> = {
            let next = self.pending.as_ref().expect("just set");
            next.iter().map(|r| r[..self.halo.min(r.len())].to_vec()).collect()
        };
        let head: Vec<&[f32]> = head.iter().map(Vec::as_slice).collect();
        let out = self.process(&pending, &head)?;
        self.tail = pending.iter().map(|r| r[r.len().saturating_sub(self.halo)..].to_vec()).collect();
        Ok(Some(out))
    }

    /// The last window, processed (no context after it).
    pub fn finish(&mut self) -> Result<Option<Vec<Vec<f32>>>, PipelineError> {
        let Some(pending) = self.pending.take() else { return Ok(None) };
        let none: Vec<&[f32]> = vec![&[]; self.channels];
        self.process(&pending, &none).map(Some)
    }

    /// `rows` with the held tail before it and `head` after it through the script; the part of the
    /// answer that stands for `rows`.
    fn process(&mut self, rows: &[Vec<f32>], head: &[&[f32]]) -> Result<Vec<Vec<f32>>, PipelineError> {
        let before = self.tail.first().map_or(0, Vec::len);
        let after = head.first().map_or(0, |h| h.len());
        let len = rows.first().map_or(0, Vec::len);
        let total = before + len + after;
        let mut data = Vec::with_capacity(self.channels * total);
        for c in 0..self.channels {
            data.extend_from_slice(&self.tail[c]);
            data.extend_from_slice(&rows[c]);
            data.extend_from_slice(head[c]);
        }
        // One counter for the process: stages running at once never share a folder
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = kitchen_scripts::worker::scratch_root().join(format!("dspk-script-{}-{call}", std::process::id()));
        let fail = |m: String| PipelineError::Compute(format!("script {}: {m}", self.script.path.display()));
        std::fs::create_dir_all(&dir).map_err(|e| fail(e.to_string()))?;
        let result = (|| {
            write_npy(&dir.join("signal.npy"), &[self.channels, total], &data).map_err(|e| fail(e.to_string()))?;
            let out_file = match &mut self.runner {
                Runner::Python(worker) => {
                    let function = self.script.interface.as_ref().map(|i| i.function.clone()).unwrap_or_default();
                    let request = json!({
                        "function": function,
                        "inputs": { &self.input: {"file": "signal.npy", "format": "npy"} },
                        "params": self.params,
                        "piece": null,
                        "outputs": [&self.output],
                    });
                    std::fs::write(dir.join("request.json"), request.to_string()).map_err(|e| fail(e.to_string()))?;
                    let outputs = worker.call(&self.script.path, &dir).map_err(fail)?;
                    let file =
                        outputs.get(&self.output).ok_or_else(|| fail(format!("it wrote no {:?}", self.output)))?;
                    dir.join(&file.file)
                }
                Runner::Rust(program) => {
                    // meta.txt, as kitchen-scripts' harness reads it; every parameter (its default
                    // unless the node sets it): the harness has no defaults of its own
                    let mut meta = format!("input {} signal.npy\n", self.input);
                    for p in self.script.interface.as_ref().map(|i| i.params.as_slice()).unwrap_or_default() {
                        let v = self.params.get(&p.name).cloned().unwrap_or_else(|| p.default.to_json());
                        match v.as_f64().or_else(|| v.as_bool().map(|b| f64::from(u8::from(b)))) {
                            Some(x) => meta.push_str(&format!("param {} {x}\n", p.name)),
                            None => meta.push_str(&format!(
                                "text {} {}\n",
                                p.name,
                                v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())
                            )),
                        }
                    }
                    meta.push_str(&format!("output {0} {0}.out.npy\n", self.output));
                    std::fs::write(dir.join("meta.txt"), meta).map_err(|e| fail(e.to_string()))?;
                    let status =
                        std::process::Command::new(&*program).arg(&dir).status().map_err(|e| fail(e.to_string()))?;
                    if !status.success() {
                        return Err(fail(format!("it ended with {status}")));
                    }
                    dir.join(format!("{}.out.npy", self.output))
                }
            };
            let (shape, values) = read_npy(&out_file).map_err(fail)?;
            if shape != [self.channels, total] {
                return Err(fail(format!(
                    "it returned shape {shape:?}; a pipeline script returns the signal's shape [{}, {total}]",
                    self.channels
                )));
            }
            Ok((0..self.channels).map(|c| values[c * total + before..c * total + before + len].to_vec()).collect())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }
}

/// Writes a C-order float32 `.npy` of `shape`.
fn write_npy(path: &Path, shape: &[usize], values: &[f32]) -> std::io::Result<()> {
    let dims = match shape {
        [n] => format!("({n},)"),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {dims}, }}");
    // Magic (6) + version (2) + length (2) + header + newline, a multiple of 64
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out)
}

/// Reads a C-order `.npy` of float32 or float64 as float32: its shape and values.
fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not an .npy file", path.display()));
    }
    let (len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12),
    };
    let header = std::str::from_utf8(&bytes[start..start + len]).map_err(|e| e.to_string())?;
    if header.contains("'fortran_order': True") {
        return Err("the script returned a Fortran-order array (return np.ascontiguousarray(...))".into());
    }
    let shape_text = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or("no shape")?;
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| "a bad shape"))
        .collect::<Result<_, _>>()?;
    let data = &bytes[start + len..];
    let values = if header.contains("'<f4'") {
        data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    } else if header.contains("'<f8'") {
        data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")) as f32).collect()
    } else {
        return Err(format!("the script returned {header} (float32 or float64 expected)"));
    };
    Ok((shape, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_round_trips() {
        let dir = std::env::temp_dir().join(format!("dspk-npy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.npy");
        let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        write_npy(&path, &[3, 4], &values).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!((10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize) % 64, 0);
        assert_eq!(read_npy(&path).unwrap(), (vec![3, 4], values));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
