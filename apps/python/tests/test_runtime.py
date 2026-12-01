"""`dspk.runtime`: listing, choosing and resetting the compute runtime."""

import pytest

import dspk


def test_version_matches_the_crates():
    assert dspk.__version__ == "0.0.14"


def test_available_lists_compiled_runtimes_gpus_first():
    names = dspk.runtime.available()
    assert names, "at least one runtime is compiled in"
    assert set(names) <= {"wgpu", "cuda", "hip", "cpu"}
    if "cpu" in names:
        assert names[-1] == "cpu"


def test_set_and_reset():
    from conftest import RUNTIMES

    try:
        # The runtimes that can run here (a compiled-in one without its driver is refused: below)
        for name in RUNTIMES:
            dspk.runtime.set(name)
            assert dspk.runtime.current() == name
        dspk.runtime.set(None)
        assert dspk.runtime.current() in dspk.runtime.available()
    finally:
        # Back to the session's runtime (conftest): later tests that do not pass runtime= rely on it
        dspk.runtime.set(RUNTIMES[0] if RUNTIMES else None)


def test_unknown_runtime_is_refused():
    with pytest.raises(ValueError, match="unknown compute backend"):
        dspk.runtime.set("tpu")


def test_a_runtime_without_device_is_refused(monkeypatch):
    """A compiled-in runtime that cannot run here (no driver, no device) is refused up front with
    ValueError (kitchen-compute checks it), not a panic.

    Only checkable where some compiled-in runtime has no device; the CI runner (no GPU) is one.
    """
    import numpy as np

    from conftest import RUNTIMES

    missing = [r for r in dspk.runtime.available() if r not in RUNTIMES and r != "hip"]
    if not missing:
        pytest.skip("every compiled-in runtime is usable here")
    with pytest.raises(ValueError, match="cannot run here"):
        dspk.ops.filter.iir(np.zeros((1, 64), np.float32), 1_000.0, "lowpass", 100.0, runtime=missing[0])
