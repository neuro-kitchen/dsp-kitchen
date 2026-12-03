# %% [markdown]
# # MountainSort 5 validation: our output vs Kilosort4's saved results
# There is no MountainSort 5 reference on this recording, so its units are compared with Kilosort4's
# (`.datasets/kilosort4/saved_results/`), as a second, independent sorter on the same data.
#
#     uv run python benchmarks/sorters/mountainsort5_validation.py [--rerun] [name=value ...]
#
# `--rerun` sorts again instead of reading an earlier run; `name=value` sets a sorter flag. Writes
# `results/mountainsort5_validation.json`. Needs the sorter program (see `sorter_cli.py`).
#
# Data (local, git-ignored): `.datasets/kilosort4/ZFM-02370_mini.imec0.ap.short.bin` (+ `.meta`),
# `.datasets/kilosort4/saved_results/` (see benchmarks/README.md).

# %%
from ks4_comparison import validate

validate("mountainsort5", near_um=60.0)
