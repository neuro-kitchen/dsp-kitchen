# %% [markdown]
# # Script nodes: your own filter in a dspk pipeline, against dspk's own
# The same zero-phase Butterworth band-pass (order 5, 300–6000 Hz) four ways over one part of a
# Neuropixels recording (Kilosort 4's test file, 385 channels at 30 kHz):
#
# - **dspk `iir`**: dspk's own node in a pipeline (`dspk.pipeline.run`), on the default runtime;
# - **scipy script node**: `playground/06_pipelines/scripts/scipy_bandpass.py` as a `script` node
#   (one warm Python worker, window by window with a 3000-sample halo);
# - **Rust script node**: `bandpass.rs` beside it, compiled once by the pipeline (std only);
# - **scipy `.apply`**: the same Python function moved over the windows in this process.
#
# Each output is compared with scipy's `sosfiltfilt` on the whole part at once (float64): the worst
# difference relative to the signal's peak, inside and at the part's two ends (the first and last
# 3000 samples). Times are one run end to end (read, filter, write), after one warm-up run of each
# case (Python's imports, the Rust compile, dspk's kernels).
#
#     uv run python benchmarks/signal-operations/script_nodes.py [--seconds 5]
#
# Writes `benchmarks/signal-operations/results/script_nodes.json` (plating's record).

# %% Settings
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import signal as sp

import dspk
from plating import results

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seconds", type=float, default=5.0, help="length of the part filtered")
parser.add_argument("--recording", type=Path, default=None, help="a recording dspk opens (default: Kilosort 4's test file)")
args, _ = parser.parse_known_args()

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
SCRIPTS = ROOT / "playground" / "06_pipelines" / "scripts"
RECORDING = args.recording or ROOT.parent / "datasets" / "kilosort4" / "ZFM-02370_mini.imec0.ap.short.bin"
BAND = (300.0, 6_000.0)
EDGE = 3_000
TOLERANCE = 1e-4

rec = dspk.io.open(RECORDING)
fs = rec.sample_rate
n = int(args.seconds * fs)
x = rec.read(start=0, stop=n)  # float32, (channels, samples), in µV
work = Path(tempfile.mkdtemp(prefix="dspk-script-nodes-"))
dspk.io.write_zarr(x, work / "part.zarr", fs, unit="µV")
for name in ("scipy_bandpass.py", "bandpass.rs"):
    shutil.copy(SCRIPTS / name, work / name)
(work / ".venv").symlink_to((ROOT / ".venv").resolve())  # the script worker's Python
print(f"{rec.channel_count} channels × {n} samples ({args.seconds:g} s) of {RECORDING.name}")

# %% The reference: scipy on the whole part at once
sos = sp.butter(5, BAND, "bandpass", fs=fs, output="sos")
start = time.perf_counter()
ref = sp.sosfiltfilt(sos, x.astype(np.float64), axis=1, padtype="odd", padlen=dspk.ops.filter.settling_samples(sos))
ref_s = time.perf_counter() - start


def pipeline(node: dict) -> callable:
    spec = {
        "dspk_pipeline": 1,
        "nodes": {"raw": {"op": "read", "path": "part.zarr"}, "band": node, "out": {"op": "write", "path": "out.zarr", "format": "zarr"}},
        "edges": [["raw", "band"], ["band", "out"]],
    }

    def call() -> np.ndarray:
        (report,) = dspk.pipeline.run(spec, work)
        return dspk.io.open(report["output"]).read()

    return call


def apply() -> np.ndarray:
    import importlib.util

    spec = importlib.util.spec_from_file_location("scipy_bandpass", work / "scipy_bandpass.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.scipy_bandpass.apply(dspk.io.open(work / "part.zarr"))


CASES = {
    "dspk iir node": pipeline({"op": "iir", "band": "bandpass", "cutoff": list(BAND)}),
    "scipy script node": pipeline({"op": "script", "path": "scipy_bandpass.py"}),
    "Rust script node": pipeline({"op": "script", "path": "bandpass.rs"}),
    "scipy .apply": apply,
}

# %% Run: one warm-up, then one timed run of each
cases = []
peak = float(np.max(np.abs(ref)))
for name, call in CASES.items():
    call()
    start = time.perf_counter()
    y = call()
    seconds = time.perf_counter() - start
    inside = float(np.max(np.abs(y[:, EDGE:-EDGE] - ref[:, EDGE:-EDGE]))) / peak
    ends = float(max(np.max(np.abs(y[:, :EDGE] - ref[:, :EDGE])), np.max(np.abs(y[:, -EDGE:] - ref[:, -EDGE:])))) / peak
    rate = x.size / seconds / 1e6
    print(f"{name:18s} {seconds:7.2f} s  {rate:7.1f} M samples/s  error inside {inside:.1e}, at the ends {ends:.1e}")
    cases.append(results.compare(name, y, ref, tolerance=TOLERANCE, dspk_ms=seconds * 1e3, reference_ms=ref_s * 1e3,
                                 error_inside=inside, error_ends=ends, samples_per_s=x.size / seconds))
print(f"{'scipy whole (ref)':18s} {ref_s:7.2f} s  {x.size / ref_s / 1e6:7.1f} M samples/s  (in memory, no read or write)")

# %% Save
path = results.write(RESULTS / "script_nodes.json", "signal-operations/script-nodes", cases,
                     reference={"name": "scipy.signal.sosfiltfilt", "on": "the whole part, float64"},
                     notes=f"{rec.channel_count} channels × {n} samples of {RECORDING.name}; times end to end (read, filter, write) after one warm-up; reference time in memory.")
print("record:", path)
shutil.rmtree(work, ignore_errors=True)
