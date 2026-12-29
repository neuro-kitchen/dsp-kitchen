# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pynwb", "hdmf-zarr"]
# ///
# %% [markdown]
# # Raw int16 codecs: does NWB read them?
# For each setting of `raw_codecs.py`, writes one second of the same recording as an NWB Zarr
# file's ElectricalSeries (pynwb + hdmf-zarr, zarr v3), with that compressor, filters, chunks and
# shards, opens it again with pynwb, and compares the data.
#
#     uv run benchmarks/signal-operations/raw_codecs_nwb.py
#
# Writes `results/raw_codecs_nwb.json`.

# %%
import datetime
import json
import os
import shutil
from pathlib import Path

import hdmf_zarr
import numcodecs
import numcodecs.zarr3
import numpy as np
import pynwb
import zarr.codecs
from hdmf_zarr import NWBZarrIO, ZarrDataIO

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DSP_KITCHEN_DATA", ROOT.parent / "datasets"))
RECORDING = DATA_DIR / "kilosort4" / "ZFM-02370_mini.imec0.ap.short.bin"
CHANNELS = 385
RATE = 30_000
WORK = ROOT / "target" / "raw_codecs_nwb"
OUTPUT = Path(__file__).resolve().parent / "results" / "raw_codecs_nwb.json"

data = np.fromfile(RECORDING, dtype="<i2", count=CHANNELS * RATE).reshape(-1, CHANNELS)
zstd = zarr.codecs.ZstdCodec(level=3)
bitshuffle = zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
delta = numcodecs.zarr3.Delta(dtype="<i2")
#: (name, filters, compressor, chunks, shards)
CASES = [
    ("zstd 3 (default), 1 s × all", None, zstd, (RATE, CHANNELS), None),
    ("zstd 3, 1 s × 64 ch", None, zstd, (RATE, 64), None),
    ("blosc-zstd bitshuffle, 1 s × all", None, bitshuffle, (RATE, CHANNELS), None),
    # NWB keeps (time, channels): delta along a chunk of one channel's samples
    ("delta + zstd 3, 1 s × 1 ch", [delta], zstd, (RATE, 1), None),
    ("zstd 3, sharded: 100 ms × 35 ch in 1 s × all", None, zstd, (RATE // 10, 35), (RATE, CHANNELS)),
]


def nwb_with(series_data):
    nwb = pynwb.NWBFile("raw codecs", "raw-codecs", datetime.datetime.now(datetime.timezone.utc))
    device = nwb.create_device("probe")
    group = nwb.create_electrode_group("shank", "probe shank", "unknown", device)
    for _ in range(CHANNELS):
        nwb.add_electrode(group=group, location="unknown")
    region = nwb.create_electrode_table_region(list(range(CHANNELS)), "all")
    nwb.add_acquisition(pynwb.ecephys.ElectricalSeries(name="raw", data=series_data, electrodes=region, rate=float(RATE)))
    return nwb


cases = []
for name, filters, compressor, chunks, shards in CASES:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    path = WORK / "raw.nwb.zarr"
    options = {"shards": shards} if shards else {}
    wrapped = ZarrDataIO(data=data, chunks=chunks, compressors=[compressor], filters=filters, **options)
    with NWBZarrIO(str(path), mode="w") as io:
        io.write(nwb_with(wrapped))
    with NWBZarrIO(str(path), mode="r") as io:
        back = np.asarray(io.read().acquisition["raw"].data[:])
    ok = bool(np.array_equal(back, data))
    cases.append({"name": name, "readable": ok})
    print(f"{name:<46} {'read back equal' if ok else 'DIFFERS'}")
shutil.rmtree(WORK, ignore_errors=True)

OUTPUT.parent.mkdir(exist_ok=True)
OUTPUT.write_text(
    json.dumps(
        {
            "benchmark": "raw_codecs_nwb",
            "pynwb": pynwb.__version__,
            "hdmf_zarr": hdmf_zarr.__version__,
            "numcodecs": numcodecs.__version__,
            "cases": cases,
        },
        indent=2,
    )
    + "\n"
)
print(f"wrote {OUTPUT.relative_to(ROOT)}")
