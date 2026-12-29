# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "zarr>=3", "numcodecs>=0.15"]
# ///
# %% [markdown]
# # Raw int16 recordings: which Zarr codec a device should write
# A device records its raw data as it comes (int16 for Neuropixels). This writes 10 s of a real
# Neuropixels recording (385 channels, 30 kHz) with each codec and chunk shape, and records the
# size on disk, the write time, and the time to read the windows a viewer asks for: one second of
# 32 channels, and 100 ms of every channel. The median of `REPEATS`; every store read back and
# compared with what was written. Read times come from the page cache (the store was just
# written): they measure decompression, not the disk.
#
#     uv run benchmarks/signal-operations/raw_codecs.py
#
# Writes `results/raw_codecs.json`. NWB readability of the same settings: `raw_codecs_nwb.py`.
#
# Data (local, git-ignored): `datasets/kilosort4/ZFM-02370_mini.imec0.ap.short.bin`.
#
# Orientation: NWB stores (time, channels). Delta works along the flattened chunk, so it runs
# along time only with chunks of one channel's samples in a row: the delta cases store
# (channels, time).

# %%
import json
import os
import platform
import shutil
import statistics
import time
from pathlib import Path

import numcodecs
import numpy as np
import zarr
import zarr.codecs

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DSP_KITCHEN_DATA", ROOT.parent / "datasets"))
RECORDING = DATA_DIR / "kilosort4" / "ZFM-02370_mini.imec0.ap.short.bin"
CHANNELS = 385
RATE = 30_000
SECONDS = 10
#: On the real disk, not tmpfs, inside the build folder (git-ignored).
WORK = ROOT / "target" / "raw_codecs"
OUTPUT = Path(__file__).resolve().parent / "results" / "raw_codecs.json"
REPEATS = 3

data = np.fromfile(RECORDING, dtype="<i2", count=CHANNELS * RATE * SECONDS).reshape(-1, CHANNELS)
by_channel = np.ascontiguousarray(data.T)


def zstd2(level=3):
    return numcodecs.Zstd(level=level)


def blosc2(shuffle):
    return numcodecs.Blosc(cname="zstd", clevel=3, shuffle=shuffle)


#: (name, array, zarr format, chunks, shards, filters, compressor)
CASES = [
    ("none, 1 s × all", data, 2, (RATE, CHANNELS), None, None, None),
    ("zstd 3 (default), 1 s × all", data, 2, (RATE, CHANNELS), None, None, zstd2()),
    ("zstd 3, 1 s × 64 ch", data, 2, (RATE, 64), None, None, zstd2()),
    ("zstd 3, 100 ms × all", data, 2, (RATE // 10, CHANNELS), None, None, zstd2()),
    ("blosc-zstd byteshuffle, 1 s × all", data, 2, (RATE, CHANNELS), None, None, blosc2(numcodecs.Blosc.SHUFFLE)),
    ("blosc-zstd bitshuffle, 1 s × all", data, 2, (RATE, CHANNELS), None, None, blosc2(numcodecs.Blosc.BITSHUFFLE)),
    ("delta + zstd 3, ch × 1 s", by_channel, 2, (CHANNELS, RATE), None, [numcodecs.Delta(dtype="<i2")], zstd2()),
    (
        "delta + blosc-zstd bitshuffle, ch × 1 s",
        by_channel,
        2,
        (CHANNELS, RATE),
        None,
        [numcodecs.Delta(dtype="<i2")],
        blosc2(numcodecs.Blosc.BITSHUFFLE),
    ),
    ("zstd 3, sharded: 100 ms × 35 ch in 1 s × all", data, 3, (RATE // 10, 35), (RATE, CHANNELS), None, "zstd"),
    ("zstd 3, sharded: 1 s × 35 ch in 10 s × all", data, 3, (RATE, 35), (RATE * 10, CHANNELS), None, "zstd"),
]


def size_of(store: Path) -> int:
    return sum(p.stat().st_size for p in store.rglob("*") if p.is_file())


def create(path, array, fmt, chunks, shards, filters, compressor):
    if fmt == 2:
        return zarr.create_array(
            store=str(path),
            shape=array.shape,
            dtype=array.dtype,
            chunks=chunks,
            zarr_format=2,
            filters=filters,
            compressors=compressor,
        )
    return zarr.create_array(
        store=str(path),
        shape=array.shape,
        dtype=array.dtype,
        chunks=chunks,
        shards=shards,
        zarr_format=3,
        compressors=[zarr.codecs.ZstdCodec(level=3)] if compressor == "zstd" else None,
    )


def windows(z, transposed):
    """One second of 32 channels from the middle, then 100 ms of every channel."""
    t0 = RATE * 4
    if transposed:
        return z[176:208, t0 : t0 + RATE], z[:, t0 : t0 + RATE // 10]
    return z[t0 : t0 + RATE, 176:208], z[t0 : t0 + RATE // 10, :]


cases = []
raw_bytes = data.nbytes
print(f"{RECORDING.name}: {SECONDS} s, {CHANNELS} channels int16 ({raw_bytes / 1e6:.0f} MB)")
print(f"{'setting':<46} {'MB':>7} {'ratio':>6} {'write ms':>9} {'1 s × 32 ms':>12} {'100 ms × all ms':>16}")
for name, array, fmt, chunks, shards, filters, compressor in CASES:
    transposed = array is by_channel
    writes, reads_a, reads_b = [], [], []
    size = 0
    for _ in range(REPEATS):
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True)
        path = WORK / "raw.zarr"
        t = time.perf_counter()
        z = create(path, array, fmt, chunks, shards, filters, compressor)
        z[...] = array
        writes.append(time.perf_counter() - t)
        size = size_of(path)
        z = zarr.open_array(str(path), mode="r")
        t = time.perf_counter()
        a, _ = windows(z, transposed)
        reads_a.append(time.perf_counter() - t)
        t = time.perf_counter()
        _, b = windows(z, transposed)
        reads_b.append(time.perf_counter() - t)
        ea, eb = windows(array, transposed)
        assert np.array_equal(a, ea) and np.array_equal(b, eb), name
        assert np.array_equal(z[...], array), name
    case = {
        "name": name,
        "zarr_format": fmt,
        "chunks": list(chunks),
        "shards": list(shards) if shards else None,
        "bytes": size,
        "ratio": raw_bytes / size,
        "write_ms": statistics.median(writes) * 1e3,
        "read_1s_32ch_ms": statistics.median(reads_a) * 1e3,
        "read_100ms_all_ms": statistics.median(reads_b) * 1e3,
    }
    cases.append(case)
    print(
        f"{name:<46} {size / 1e6:>7.1f} {case['ratio']:>6.2f} {case['write_ms']:>9.0f}"
        f" {case['read_1s_32ch_ms']:>12.1f} {case['read_100ms_all_ms']:>16.1f}"
    )
shutil.rmtree(WORK, ignore_errors=True)

OUTPUT.parent.mkdir(exist_ok=True)
OUTPUT.write_text(
    json.dumps(
        {
            "benchmark": "raw_codecs",
            "recording": RECORDING.name,
            "seconds": SECONDS,
            "channels": CHANNELS,
            "raw_bytes": raw_bytes,
            "zarr": zarr.__version__,
            "numcodecs": numcodecs.__version__,
            "machine": {"system": platform.system(), "processor": platform.processor(), "cpus": os.cpu_count()},
            "repeats": REPEATS,
            "cases": cases,
        },
        indent=2,
    )
    + "\n"
)
print(f"wrote {OUTPUT.relative_to(ROOT)}")
