# %% [markdown]
# # 09 · Sorting — 3. Kilosort 4 reading through dspk
# Kilosort 4 sorts a recording it is given as an array: anything with `shape`, `dtype` and slicing
# (`run_kilosort(..., file_object=…)`). `dspk.io.as_array(rec)` is that array for every format
# dspk opens (SpikeGLX, Open Ephys, Intan, NWB, Zarr, …), shape `(samples, channels)`. Kilosort
# asks for one batch at a time (60 000 samples and 61 on each side); dspk reads only those samples
# from the file, so the recording is never held in memory whatever its size. dspk does nothing else
# here: Kilosort filters, whitens and sorts as it always does.
#
# Below, Kilosort sorts the test recording twice, reading the `.bin` itself and reading through
# dspk, each in a process of its own (for its time and peak memory); then the two sortings are
# compared unit by unit. Kilosort is not a dspk dependency (it is GPL-3.0): run with
#
#     uv run --with kilosort python playground/09_sorting/03_kilosort_reads_through_dspk.py
#
# Needs the recording (`00_fetch_kilosort_data.py`). Any other recording: `--recording <path>`
# and `--probe <Kilosort probe file>`.

# %%
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import dspk

DATA = Path(__file__).resolve().parents[1] / "datasets" / "kilosort4"
parser = argparse.ArgumentParser()
parser.add_argument("--recording", type=Path, default=DATA / "ZFM-02370_mini.imec0.ap.short.bin")
parser.add_argument("--probe", default="NeuroPix1_default.mat", help="a probe file, or a name in Kilosort's probe folder")
parser.add_argument("--reader", choices=("kilosort", "dspk"), help="run one sort (used by this script itself)")
args, _ = parser.parse_known_args()


def sort(reader: str) -> dict:
    """One Kilosort run, reading the file itself or through dspk; its results folder."""
    from kilosort import run_kilosort

    rec = dspk.io.open(args.recording)
    out = args.recording.parent / f"kilosort4_{reader}"
    if Path(args.probe).is_file():
        probe = {"probe_path": args.probe}
    else:
        from kilosort.utils import PROBE_DIR, download_probes

        if not (PROBE_DIR / args.probe).is_file():
            download_probes()  # Kilosort's standard probes, once
        probe = {"probe_name": args.probe}
    settings = {"n_chan_bin": rec.channel_count, "fs": rec.sample_rate, **probe}
    start = time.perf_counter()
    if reader == "dspk":
        # dspk reads; Kilosort only needs `filename` to exist (its folder names the results)
        run_kilosort(settings, filename=args.recording, file_object=dspk.io.as_array(rec), results_dir=out)
    else:
        run_kilosort(settings, filename=args.recording, results_dir=out)
    seconds = time.perf_counter() - start
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return {"reader": reader, "seconds": seconds, "peak_gib": peak_gib, "results": str(out)}


if args.reader:
    print(json.dumps(sort(args.reader)))
    raise SystemExit

# %% Both sorts, each in its own process
rec = dspk.io.open(args.recording)
print(f"{args.recording.name}: {rec.channel_count} channels, {rec.duration:.0f} s, {args.recording.stat().st_size / 2**30:.2f} GiB")
runs = {}
for reader in ("kilosort", "dspk"):
    child = subprocess.run([sys.executable, __file__, "--reader", reader, "--recording", str(args.recording), "--probe", args.probe],
                           capture_output=True, text=True)
    if child.returncode:
        raise SystemExit(child.stderr)
    runs[reader] = json.loads(child.stdout.strip().splitlines()[-1])
    r = runs[reader]
    print(f"Kilosort reading through {reader:8s}: {r['seconds']:6.1f} s, peak memory {r['peak_gib']:.2f} GiB")

# %% The two sortings, unit by unit
from dspk.synapse import io, metrics  # noqa: E402

a = io.Sorting.load(Path(runs["kilosort"]["results"]))
b = io.Sorting.load(Path(runs["dspk"]["results"]))
cmp = metrics.compare_sortings(a, b)
best = cmp["agreement"].max(axis=1)
print(f"Kilosort's own reader: {a}")
print(f"through dspk:          {b}")
print(f"{len(cmp['well_detected'])} of {len(a)} units found again at ≥ {metrics.DEFAULT_AGREEMENT_THRESHOLD:.0%} agreement; "
      f"median best agreement {np.median(best):.2f}")

# %% [markdown]
# On a laptop (RTX 2070 Max-Q), 2026-12-10, Kilosort 4.1.7: both sorts took 94 s and gave the same
# sorting, the same 137 381 spikes and every one of the 266 units found again (median agreement
# 1.00; 267 units through dspk). Peak resident memory was 2.3 GiB reading the file itself and
# 3.4 GiB through dspk: the extra 1 GiB is the file's pages dspk keeps mapped once read (page cache
# the system takes back when it needs it, not a copy); what dspk allocates stays at one batch.
