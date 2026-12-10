---
title: Recordings
description: "Open, read and write recordings from Python."
sidebar:
  order: 1
---

Opening a file reads only its metadata. Samples are read when you ask for them.

```python
import dspk

rec = dspk.io.open("session.zarr")
rec.channel_count, rec.samples, rec.sample_rate, rec.duration
rec.channel_names, rec.units

first_second = rec.read(start=0, stop=30_000)              # all channels
some = rec.read(channels=[3, 0], start=0, stop=30_000)     # in the order given
```

`read` returns `(channels, samples)` float32 in each channel's unit.

## Files with several sources

Containers such as NWB hold several recordings. List them first:

```python
for s in dspk.io.sources("session.nwb.zarr"):
    print(s.id, s.channel_count, s.sample_rate)

rec = dspk.io.open("session.nwb.zarr", source="acquisition/EMG")
```

## Writing

```python
dspk.io.write_zarr(data, "out.zarr", 30_000.0, unit="µV")              # float32
dspk.io.write_raw(counts, "out.bin", 30_000.0, gain=0.195, unit="µV")  # integers kept as they are
```

For data that doesn't fit in memory, [`ZarrWriter`](/dsp-kitchen/reference/python/io/#zarrwriter)
takes blocks one at a time.

## dspk as another tool's data loader

`dspk.io.as_array(rec)` is the recording as an array of `(samples, channels)` float32 that reads
only what is sliced: `view[a:b]` reads samples `a` to `b` from the file. Tools that take an
array-like recording and read it batch by batch get every format dspk opens, without converting
the file and without holding it in memory. Kilosort 4, for one:

```python
from kilosort import run_kilosort
import dspk

rec = dspk.io.open("recording.nwb")            # any format dspk opens
settings = {"n_chan_bin": rec.channel_count, "fs": rec.sample_rate, "probe_name": "NeuroPix1_default.mat"}
run_kilosort(settings, filename="recording.nwb", file_object=dspk.io.as_array(rec))
```

Kilosort asks for 60 000 samples at a time (and 61 on each side) and does its own filtering and
whitening; dspk only reads. On Kilosort's 45 s Neuropixels test recording (385 channels, 1 GiB)
both ways took 94 s, and gave the same sorting: the same 137 381 spikes, every one of Kilosort's
266 units found again (median agreement 1.00). Memory dspk allocates stays at a batch; the file's
pages it has read stay mapped and count in the process's resident size until the system needs
them (1 GiB here, the file's size: page cache, not a copy). See the
[course page](/dsp-kitchen/plugins/synapse/learn/course/sorting/kilosort-reads-through-dspk/).

`dspk.io.formats()` lists what `open` recognizes. Neural formats (SpikeGLX, NWB) come with the
[Synapse plugin](/dsp-kitchen/plugins/synapse/learn/formats-and-probes/).

Full details: [`dspk.io`](/dsp-kitchen/reference/python/io/).
