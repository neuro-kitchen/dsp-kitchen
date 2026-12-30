---
title: Add an operation
description: "From a kernel to the pipeline, Python and the app."
sidebar:
  order: 3
---

An operation has one pattern, from kernel to every tool. Each step is small, and skipping one leaves a
tool without the operation.

| Step | Where | What |
|---|---|---|
| 1. Kernel | `packages/dspk/lib/dspk-ops/src/<family>/kernels/` | The CubeCL `#[cube]` kernel, beside the code that launches it |
| 2. Function | `packages/dspk/lib/dspk-ops/src/<family>/` | `execute_<name>`: data first with its shape, then `sample_rate`, then one settings struct |
| 3. Stage | `packages/dspk/lib/dspk-ops/src/pipeline/stage.rs` | A `Stage` variant, with its `settling` (context it needs) |
| 4. Spec node | `packages/dspk/lib/dspk/src/pipeline/spec.rs` | A `Node` variant with visible defaults, mapped in `prepare.rs` |
| 5. Python | `packages/python/` | The native function, the `dspk.ops.<family>` and `dspk.ops.stage` wrappers, a numpy-style docstring |
| 6. App | `apps/desktop/core/src/screens/pipeline/catalog.rs` | A catalog entry, with presets |
| 7. Docs | `docs/` | Regenerate the references; add it to [Operations](/dsp-kitchen/operations/) |

## Changing its numbers

The reference tests (`packages/dspk/lib/dspk-pipeline/tests/references/`) refuse a change of results. A
faster variant must pass them as they are. When the new numbers are meant, the operation gets a new
version and the old one stays:

1. Add the version to the operation's `VERSIONS`, beside its code in `dspk-ops`, with one sentence: what
   changed and why. Users read it.
2. Give its `Node` variant the `version` field, and choose the code by version in one place
   (`packages/dspk/lib/dspk-pipeline/src/versions.rs` says how). Keep the older code.
3. Add a case with the new version to `tests/references/cases.rs`. The values there already stay.

[What users are promised](/dsp-kitchen/reference/versions/).

## Rules

- **Test against a host reference** on every runtime, with odd sizes.
- **Every tunable value is a setting** with a visible default, not a buried constant.
- **Keep the stored dtype** to the device, and convert in the kernel.
- **No loop on a flag** set inside it. Bound every loop by a counter or a compile-time constant
  ([why](/dsp-kitchen/gpu/pitfalls/)).
- **Several exact implementations?** Let the autotuner choose, and test each against the scalar version.

After changing bindings, regenerate the stubs:

```sh
PY=$(realpath .venv/bin/python)
LIB=$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")
cd packages/python && LD_LIBRARY_PATH=$LIB PYO3_PYTHON=$PY cargo run --profile validate --bin stub_gen
```

Then the generated pages:

```sh
uv run --no-project --with griffe==2.4.1 python -I docs/scripts/python_api.py
python3 docs/scripts/cli_reference.py    # needs dspk and the sorter programs built
```
