"""Your Python function as a dspk operation: in a script the app runs, and over a recording here.

Mark a function of a window with :func:`op` (and :func:`param`, :func:`input`, :func:`output`)::

    import numpy as np
    import dspk

    @dspk.op(family="Smooth", halo=12)
    @dspk.param("width", 25, min=3, max=301, unit="samples")
    def moving_average(x: dspk.Signal, width: int = 25) -> dspk.Signal:
        \"\"\"A moving average of ``width`` samples on every channel.\"\"\"
        k = np.ones(width, dtype=np.float32) / width
        return np.stack([np.convolve(c, k, mode="same") for c in x])

- **In the app** (Code workspace, a script node in the Pipeline): the app reads what the decorators
  say from the file (kitchen-scripts), checks the script, and runs it out of process window by
  window, with ``halo`` samples of context on each side, as its own ops run.
- **Here**: the function is unchanged (``moving_average(x)`` is a plain call), and the decorator
  adds the window mover of :mod:`dspk.custom`: ``moving_average.apply(rec, width=51)`` gives the
  whole recording processed, ``moving_average.write(rec, "out.zarr")`` writes it without holding it
  in memory; an op whose output is a table (``-> dspk.Table``) gathers one row per window
  (``.apply`` is :func:`dspk.custom.measure`).

What the app reads is the same as in every neuro-kitchen app (kitchen's ``kitchen_pipeline``): the
inputs and parameters from the signature, ``halo=`` (or ``before=`` / ``after=``) samples of
context, ``name=``, ``family=``, ``description=`` (else the docstring's first line). A parameter
named ``sample_rate`` is the recording's (Hz) unless it is given, here and in the app.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from dspk import custom

__all__ = [
    "Events",
    "Signal",
    "Sorting",
    "Table",
    "input",
    "op",
    "output",
    "param",
    "port",
]


def _meta(fn) -> dict:
    meta = fn.__dict__.get("__kitchen__")
    if meta is None:
        meta = {"op": None, "params": [], "inputs": [], "outputs": []}
        fn.__kitchen__ = meta
    return meta


def port(type_name: str) -> type:
    """A type to annotate with: ``def f(x: dspk.port("signal"))``. ``Signal``, ``Events``… are
    made this way."""
    return type(type_name.capitalize(), (), {"__kitchen_port__": type_name.lower()})


Signal = port("signal")
Events = port("events")
Table = port("table")
Sorting = port("sorting")


def _is_table(fn, meta: dict) -> bool:
    ret = fn.__annotations__.get("return")
    if getattr(ret, "__kitchen_port__", None) == "table" or ret == "table":
        return True
    return any(o.get("type") == "table" for o in meta["outputs"])


def _attach(fn: Callable) -> Callable:
    """Adds ``.apply`` and ``.write`` (the window mover) to ``fn``, leaving the call as it is."""
    meta = _meta(fn)

    def settings() -> tuple[int, float]:
        o = meta["op"] or {}
        halo = int(
            max(o.get("halo", 0) or 0, o.get("before", 0) or 0, o.get("after", 0) or 0)
        )
        return halo, float(o.get("window_s", custom.DEFAULT_WINDOW_S))

    def bound(params: dict[str, Any], rec=None) -> Callable:
        # Every parameter with a default is bound by keyword, so only the data (and a `w` argument,
        # the window) stay positional: dspk.custom passes the window to a second positional one
        sig = inspect.signature(fn)
        unknown = set(params) - set(sig.parameters)
        if unknown:
            raise TypeError(
                f"{fn.__name__} has no parameter {', '.join(sorted(unknown))}"
            )
        values = {
            n: p.default for n, p in sig.parameters.items() if p.default is not p.empty
        }
        # As in the app: a parameter named sample_rate is the recording's unless it is given
        if rec is not None and "sample_rate" in sig.parameters:
            values["sample_rate"] = float(rec.sample_rate)
        values.update(params)
        return functools.partial(fn, **values) if values else fn

    def apply(rec, *, channels=None, start: int = 0, stop: int | None = None, **params):
        """``fn`` over the recording ``rec`` window by window (``params`` are its parameters): the
        processed recording as one array, or, for a table op, one row per window."""
        halo, window_s = settings()
        if _is_table(fn, meta):
            return custom.measure(
                rec,
                bound(params, rec),
                window_s=window_s,
                channels=channels,
                start=start,
                stop=stop,
            )
        return custom.Transform(bound(params, rec), halo=halo, window_s=window_s).apply(
            rec, channels=channels, start=start, stop=stop
        )

    def write(
        rec, path, *, channels=None, start: int = 0, stop: int | None = None, **params
    ):
        """``fn`` over ``rec`` written to ``path`` (Zarr) without holding it in memory."""
        if _is_table(fn, meta):
            raise TypeError(f"{fn.__name__} gives a table: use .apply")
        halo, window_s = settings()
        return custom.Transform(bound(params, rec), halo=halo, window_s=window_s).write(
            rec, path, channels=channels, start=start, stop=stop
        )

    fn.apply = apply
    fn.write = write
    return fn


def op(
    fn=None,
    *,
    name=None,
    family=None,
    description=None,
    halo=0,
    before=0,
    after=0,
    output=None,
    **extra,
):
    """Marks ``fn`` as an operation (``@dspk.op`` or ``@dspk.op(...)``).

    Parameters
    ----------
    name, family, description : str, optional
        How the app lists it (else the function's name and its docstring's first line).
    halo : int
        Samples of context the function needs on each side of a window.
    before, after : int
        Context on one side only (a causal filter: ``before=``).
    output : str, optional
        The output's type when the return annotation does not say it.
    **extra
        Kept for the app (``window_s=`` the window length here, in seconds).
    """

    def mark(f):
        args = {
            "name": name,
            "family": family,
            "description": description,
            "halo": halo,
            "before": before,
            "after": after,
            "output": output,
        }
        args.update(extra)
        _meta(f)["op"] = {k: v for k, v in args.items() if v is not None}
        return _attach(f)

    return mark(fn) if callable(fn) else mark


def param(
    name, default=None, *, min=None, max=None, unit=None, choices=None, hint=None
):
    """Declares or refines the parameter ``name``: its default, range, unit, choices, a line for people."""

    def mark(f):
        d = {
            "name": name,
            "default": default,
            "min": min,
            "max": max,
            "unit": unit,
            "choices": list(choices) if choices else None,
            "hint": hint,
        }
        _meta(f)["params"].insert(0, {k: v for k, v in d.items() if v is not None})
        return f

    return mark


def input(name, type, *, optional=False):
    """Declares the input ``name`` of type ``type`` (``"signal"``, ``"events"``)."""

    def mark(f):
        _meta(f)["inputs"].insert(
            0, {"name": name, "type": str(type), "optional": bool(optional)}
        )
        return f

    return mark


def output(name, type):
    """Declares the output ``name`` of type ``type``; with several, the function returns a dict."""

    def mark(f):
        _meta(f)["outputs"].insert(0, {"name": name, "type": str(type)})
        return f

    return mark
