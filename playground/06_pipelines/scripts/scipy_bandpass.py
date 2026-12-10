"""A Butterworth band-pass from scipy as a dspk operation: a script node in the app's Pipeline,
`dspk run` and `dspk.pipeline.run`, or `.apply` / `.write` on a recording here.

dspk hands the function each window with `halo` samples of the recording on both sides, so its
result equals `sosfiltfilt` on the whole recording (the filter's memory, ~350 samples at 30 kHz,
is well inside the halo). `sample_rate` is the recording's: dspk fills it in.
"""

import numpy as np
from scipy import signal as sp

import dspk


@dspk.op(family="Filter", halo=3_000)
@dspk.param("low", 300.0, min=1.0, max=20_000.0, unit="Hz")
@dspk.param("high", 6_000.0, min=1.0, max=20_000.0, unit="Hz")
@dspk.param("order", 5, min=1, max=10)
def scipy_bandpass(
    x: dspk.Signal,
    low: float = 300.0,
    high: float = 6_000.0,
    order: int = 5,
    sample_rate: float = 30_000.0,
) -> dspk.Signal:
    """Zero-phase Butterworth band-pass (scipy.signal.sosfiltfilt)."""
    sos = sp.butter(int(order), (low, high), "bandpass", fs=sample_rate, output="sos")
    padlen = dspk.ops.filter.settling_samples(sos)  # dspk's own iir pads the same way
    y = sp.sosfiltfilt(sos, x.astype(np.float64), axis=1, padtype="odd", padlen=min(padlen, x.shape[1] - 1))
    return y.astype(np.float32)
