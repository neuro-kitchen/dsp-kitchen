"""dspk.op: a function marked as an operation keeps its call, says what the app reads, and runs
over a recording window by window (equal to the function on the whole array within its halo)."""

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

import dspk

FS = 1_000.0


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, (2, 5_300)).astype(np.float32)
    path = tmp_path_factory.mktemp("script") / "rec.zarr"
    dspk.io.write_zarr(x, path, FS, unit="µV")
    return dspk.io.open(path), x


@dspk.op(family="Smooth", halo=20, window_s=1.0)
@dspk.param("width", 9, min=3, max=41, unit="samples")
def moving_average(x: dspk.Signal, width: int = 9) -> dspk.Signal:
    """A moving average of ``width`` samples."""
    return uniform_filter1d(x, width, axis=1, mode="nearest")


@dspk.op(window_s=1.0)
def power(x: dspk.Signal) -> dspk.Table:
    return {"rms": np.sqrt((x.astype(np.float64) ** 2).mean(axis=1))}


def test_the_call_is_unchanged_and_the_app_reads_the_marks():
    x = np.arange(20, dtype=np.float32).reshape(1, 20)
    np.testing.assert_allclose(
        moving_average(x, width=3), uniform_filter1d(x, 3, axis=1, mode="nearest")
    )
    meta = moving_average.__kitchen__
    assert meta["op"]["family"] == "Smooth" and meta["op"]["halo"] == 20
    assert meta["params"] == [
        {"name": "width", "default": 9, "min": 3, "max": 41, "unit": "samples"}
    ]
    assert dspk.Signal.__kitchen_port__ == "signal"


def test_apply_moves_the_function_over_the_windows(rec):
    r, x = rec
    for width in (9, 31):
        whole = uniform_filter1d(x, width, axis=1, mode="nearest")
        got = moving_average.apply(r, width=width)
        # Away from the recording's edges (nearest-padding there differs from the windows' context)
        np.testing.assert_allclose(
            got[:, 40:-40], whole[:, 40:-40], rtol=1e-5, atol=1e-6
        )


def test_write_and_table_ops(rec, tmp_path):
    r, x = rec
    out = tmp_path / "smoothed.zarr"
    moving_average.write(r, out, width=5)
    back = dspk.io.open(out).read()
    np.testing.assert_allclose(
        back[:, 40:-40],
        uniform_filter1d(x, 5, axis=1, mode="nearest")[:, 40:-40],
        rtol=1e-5,
        atol=1e-6,
    )
    table = power.apply(r)
    assert table["rms"].shape == (6, 2)
    with pytest.raises(TypeError, match="table"):
        power.write(r, tmp_path / "no.zarr")
    with pytest.raises(TypeError, match="no parameter"):
        moving_average.apply(r, widht=3)


@dspk.op(halo=0)
def rate_of(x: dspk.Signal, sample_rate: float = 1.0) -> dspk.Signal:
    return np.full_like(x, sample_rate)


def test_sample_rate_is_the_recordings_unless_given(rec):
    r, _ = rec
    assert np.all(rate_of.apply(r) == FS)
    assert np.all(rate_of.apply(r, sample_rate=7.0) == 7.0)
