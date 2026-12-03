"""dspk: multi-channel signal processing on any GPU or the CPU, written once in CubeCL.

Modules mirror the Rust crates: ``dspk.runtime`` chooses the compute runtime, ``dspk.io`` reads and
writes recordings, ``dspk.ops`` runs signal-processing operations on the device, ``dspk.pipeline``
runs pipelines described as data (JSON / TOML), ``dspk.synapse`` adds electrophysiology (probes,
sortings, unit metrics; ``pip install dspk[synapse]``), ``dspk.custom`` runs your own functions over
recordings window by window, ``dspk.app`` opens the desktop app (``pip install dspk[app]``). ``dspk.op`` (``dspk.script``) marks your
function as an operation the app runs in a pipeline, and runs it over a recording here.
"""

import importlib
import importlib.util
import sys

# `dspk[synapse]` installs `dspk-synapse`: this package's extension built with Synapse in. Only one
# extension is ever loaded, so there is one GPU device per runtime and one choice of runtime.
if importlib.util.find_spec("dspk_synapse") is not None:
    sys.modules["dspk._native"] = importlib.import_module("dspk_synapse._native")

from dspk import app, custom, io, ops, pipeline, remote, runtime, script
from dspk._native import __version__
from dspk.script import Events, Signal, Sorting, Table, input, op, output, param, port

__all__ = [
    "Events",
    "Signal",
    "Sorting",
    "Table",
    "__version__",
    "app",
    "custom",
    "input",
    "io",
    "op",
    "ops",
    "output",
    "param",
    "pipeline",
    "port",
    "remote",
    "runtime",
    "script",
]
if hasattr(sys.modules["dspk._native"], "synapse"):
    __all__.append("synapse")


def __getattr__(name: str):
    if name == "synapse":
        return importlib.import_module("dspk.synapse")
    raise AttributeError(f"module 'dspk' has no attribute {name!r}")
