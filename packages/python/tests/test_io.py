"""`dspk.io`: NumPy → file → recording → NumPy round trips, sources, errors."""

import numpy as np
import pytest

import dspk

SAMPLE_RATE = 30_000.0


@pytest.fixture
def signal() -> np.ndarray:
    """4 channels × 3 000 samples, a different sine per channel (µV)."""
    t = np.arange(3_000, dtype=np.float32)
    return np.stack([100.0 * np.sin(0.01 * (c + 1) * t) for c in range(4)]).astype(np.float32)


def test_formats_include_the_generic_ones():
    # Synapse, when built in, adds the neural formats
    assert {"zarr-traces", "raw"} <= set(dspk.io.formats())
    assert ("nwb" in dspk.io.formats()) == ("synapse" in dspk.__all__)


def test_raw_float32_round_trip(tmp_path, signal):
    path = tmp_path / "rec.bin"
    dspk.io.write_raw(signal, path, SAMPLE_RATE, unit="µV")
    rec = dspk.io.open(path)
    assert (rec.channel_count, rec.samples, rec.sample_rate, rec.format) == (4, 3_000, SAMPLE_RATE, "float32")
    assert rec.units == ["µV"] * 4
    assert rec.duration == pytest.approx(0.1)
    np.testing.assert_array_equal(rec.read(), signal)


def test_raw_int16_quantizes_by_gain(tmp_path, signal):
    path = tmp_path / "rec_i16.bin"
    gain = 0.25
    dspk.io.write_raw(signal, path, SAMPLE_RATE, format="int16", order="time_major", gain=gain)
    rec = dspk.io.open(path)
    assert rec.format == "int16"
    np.testing.assert_allclose(rec.read(), np.round(signal / gain) * gain, atol=1e-6)


def test_read_selects_channels_and_samples(tmp_path, signal):
    path = tmp_path / "rec.bin"
    dspk.io.write_raw(signal, path, SAMPLE_RATE)
    rec = dspk.io.open(path)
    out = rec.read(channels=[3, 1], start=100, stop=600)
    assert out.shape == (2, 500)
    np.testing.assert_array_equal(out, signal[[3, 1], 100:600])


def test_zarr_round_trip_and_sources(tmp_path, signal):
    path = tmp_path / "rec.zarr"
    dspk.io.write_zarr(signal, path, SAMPLE_RATE, unit="mV", chunk_samples=700)
    (source,) = dspk.io.sources(path)
    assert (source.channel_count, source.samples, source.sample_rate, source.unit) == (4, 3_000, SAMPLE_RATE, "mV")
    np.testing.assert_array_equal(dspk.io.open(path, source=source.id).read(), signal)


@pytest.mark.parametrize(
    ("compression", "level", "parallel"),
    [("zstd", None, True), ("zstd", 9, False), ("blosc_lz4", None, True), ("none", None, True), ("none", None, False)],
)
def test_zarr_compression_and_threads_keep_the_values(tmp_path, signal, compression, level, parallel):
    path = tmp_path / "rec.zarr"
    # 3000 samples in chunks of 700: four whole chunks and a short last one
    dspk.io.write_zarr(signal, path, SAMPLE_RATE, chunk_samples=700, compression=compression, level=level, parallel=parallel)
    np.testing.assert_array_equal(dspk.io.open(path).read(), signal)


def test_zarr_rejects_unknown_compression(tmp_path, signal):
    with pytest.raises(ValueError, match="unknown compression"):
        dspk.io.write_zarr(signal, tmp_path / "rec.zarr", SAMPLE_RATE, compression="lzma")
    with pytest.raises(ValueError, match="takes no level"):
        dspk.io.write_zarr(signal, tmp_path / "rec.zarr", SAMPLE_RATE, compression="none", level=1)


def test_float64_and_lists_are_converted(tmp_path, signal):
    path = tmp_path / "rec.bin"
    dspk.io.write_raw(signal.astype(np.float64).tolist(), path, SAMPLE_RATE)
    np.testing.assert_array_equal(dspk.io.open(path).read(), signal)


def test_errors(tmp_path, signal):
    with pytest.raises(OSError):
        dspk.io.open(tmp_path / "missing.bin")
    (tmp_path / "other.dat").write_bytes(b"\0" * 8)
    with pytest.raises(ValueError, match="cannot tell the format"):
        dspk.io.open(tmp_path / "other.dat")
    with pytest.raises(ValueError, match="2-D"):
        dspk.io.write_raw(signal[0], tmp_path / "x.bin", SAMPLE_RATE)
    path = tmp_path / "rec.bin"
    dspk.io.write_raw(signal, path, SAMPLE_RATE)
    with pytest.raises(IndexError):
        dspk.io.open(path).read(channels=[9])


@pytest.mark.parametrize("order", ["channel_major", "time_major"])
def test_integer_arrays_are_written_as_they_are(tmp_path, order):
    rng = np.random.default_rng(4)
    stored = rng.integers(-30_000, 30_000, size=(3, 5_000)).astype(np.int16)
    path = tmp_path / "amp.bin"
    dspk.io.write_raw(stored, path, SAMPLE_RATE, order=order, gain=0.195, unit="µV")
    rec = dspk.io.open(path)
    assert rec.format == "int16"
    raw = np.fromfile(path, dtype="<i2")
    on_disk = raw.reshape(3, -1) if order == "channel_major" else raw.reshape(-1, 3).T
    np.testing.assert_array_equal(on_disk, stored)  # the integers themselves, no float round trip
    np.testing.assert_allclose(rec.read(), stored.astype(np.float32) * np.float32(0.195), rtol=1e-6)


def test_float_dtypes_and_lists(tmp_path):
    x = np.random.default_rng(5).standard_normal((2, 100))
    dspk.io.write_raw(x, tmp_path / "f64.bin", SAMPLE_RATE)
    assert dspk.io.open(tmp_path / "f64.bin").format == "float64"
    dspk.io.write_raw(x.tolist(), tmp_path / "list.bin", SAMPLE_RATE)
    assert dspk.io.open(tmp_path / "list.bin").format == "float32"
    dspk.io.write_raw(x.astype(np.int64), tmp_path / "i64.bin", SAMPLE_RATE)
    assert dspk.io.open(tmp_path / "i64.bin").format == "float32", "int64 is not stored: float32"


def test_as_array_reads_only_the_slices_asked_for(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (5, 4_000)).astype(np.float32)
    dspk.io.write_zarr(x, tmp_path / "r.zarr", 1_000.0, unit="µV")
    view = dspk.io.as_array(dspk.io.open(tmp_path / "r.zarr"))
    whole = x.T
    assert view.shape == (4_000, 5) and view.dtype == np.float32 and len(view) == 4_000
    for index in (np.s_[100:2_100], np.s_[:61], np.s_[3_900:], np.s_[10:20, 2], np.s_[5:900:7, 1:4],
                  np.s_[-50:], np.s_[[3, 1, 7]], np.s_[42], np.s_[42, 3]):
        np.testing.assert_array_equal(view[index], whole[index])
    np.testing.assert_array_equal(np.asarray(view), whole)
    sub = dspk.io.as_array(dspk.io.open(tmp_path / "r.zarr"), channels=[4, 0])
    np.testing.assert_array_equal(sub[7:9], whole[7:9][:, [4, 0]])
