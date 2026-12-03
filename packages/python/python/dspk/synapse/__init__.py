"""dspk.synapse: electrophysiology on top of dspk — probes and sortings (``io``), spike detection
(``detection``), snippets (``extraction``), waveform features (``features``), clustering
(``clustering``), templates and matching (``matching``), localisation and drift (``spatial``),
and unit quality, correlograms, firing rates, evoked responses and sorting comparison
(``metrics``): the building blocks of a sorter, on NumPy arrays. ``sort`` runs a whole sorter
(Kilosort4, MountainSort 5, ...) on a recording file (``sorting``).
"""

import dspk._native as _native

if not hasattr(_native, "synapse"):
    raise ImportError('dspk.synapse is not installed: pip install "dspk[synapse]"')

from dspk.synapse import clustering, detection, extraction, features, io, matching, metrics, sorting, spatial
from dspk.synapse.sorting import sort

__all__ = ["clustering", "detection", "extraction", "features", "io", "matching", "metrics", "sort", "sorting", "spatial"]
