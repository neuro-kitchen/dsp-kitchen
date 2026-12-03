"""``dspk.synapse.sort``: the command it runs and how it reports, with a stand-in sorter program."""

import json
import os
import sys

import numpy as np
import pytest

import dspk

synapse = pytest.importorskip("dspk.synapse")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a script")

PROGRAM = '''#!{python}
import json, shutil, sys
args = sys.argv[1:]
if args == ["describe"]:
    print(json.dumps({{"interface": 1, "sorters": [{{"name": "kilosort4", "parameters": [
        {{"name": "threshold", "flag": "--threshold", "help": "", "default": 9, "choices": []}},
        {{"name": "bins", "flag": "--bins", "help": "", "default": [], "choices": []}}]}}]}}))
    sys.exit()
json.dump(args, open({record!r}, "w"))
print("for people")
print(json.dumps({{"event": "progress", "stage": "Detect", "step": 1, "steps": 2, "done": 3, "total": 4, "unit": "windows"}}))
if {fail}:
    print(json.dumps({{"event": "error", "message": "out of memory"}}))
    sys.exit(1)
out = [a.split("=", 1)[1] for a in args if a.startswith("--output=")][0]
shutil.copytree({sorting!r}, out)
'''


@pytest.fixture
def program(tmp_path, monkeypatch):
    made = tmp_path / "made.sorting.zarr"
    synapse.io.Sorting.from_spikes(np.arange(10) * 100, np.zeros(10, int), 30_000.0, 30_000).save(made)
    record = tmp_path / "args.json"
    path = tmp_path / "dspk-sort-kilosort"

    def write(fail=False):
        path.write_text(PROGRAM.format(python=sys.executable, record=str(record), sorting=str(made), fail=fail))
        path.chmod(0o755)
        return record

    monkeypatch.setenv("DSPK_SORT_KILOSORT_BIN", str(path))
    (tmp_path / "rec.bin").write_bytes(b"")
    return write


def test_sort_runs_the_program_and_loads_what_it_wrote(program, tmp_path):
    record = program()
    seen = []
    sorting = synapse.sort(tmp_path / "rec.bin", "kilosort4", probe="np1", duration_sec=60, runtime="cuda", progress=seen.append, threshold=-2.5, bins=None)
    assert isinstance(sorting, synapse.io.Sorting)
    out = tmp_path / "rec.kilosort4.sorting.zarr"
    assert out.is_dir()
    args = json.loads(record.read_text())
    assert args == [
        "--progress", "json", "--runtime", "cuda", "kilosort4", f"--output={out}", "--probe=np1", "--duration-sec=60",
        "--threshold=-2.5", "--bins=none", "--", str(tmp_path / "rec.bin"),
    ]
    assert seen == [{"stage": "Detect", "step": 1, "steps": 2, "done": 3, "total": 4, "unit": "windows"}]
    with pytest.raises(FileExistsError):
        synapse.sort(tmp_path / "rec.bin")


def test_sort_says_what_went_wrong(program, tmp_path):
    program(fail=True)
    with pytest.raises(synapse.sorting.SorterError, match="out of memory"):
        synapse.sort(tmp_path / "rec.bin")
    with pytest.raises(TypeError, match="no parameter nope; it takes bins, threshold"):
        synapse.sort(tmp_path / "rec.bin", nope=1)
    with pytest.raises(FileNotFoundError):
        synapse.sort(tmp_path / "missing.bin")
    with pytest.raises(ValueError, match="unknown sorter"):
        synapse.sort(tmp_path / "rec.bin", "kilosort9")


def test_a_failing_progress_call_stops_the_sorter(program, tmp_path):
    program()

    def stop(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        synapse.sort(tmp_path / "rec.bin", progress=stop)


def test_a_sorter_not_installed_says_how_to(tmp_path, monkeypatch):
    monkeypatch.delenv("DSPK_SORT_MS5_BIN", raising=False)
    monkeypatch.setenv("DSPK_DATA_DIR", str(tmp_path))
    assert synapse.sorting.sorters()["mountainsort5"] is False
    with pytest.raises(synapse.sorting.SorterError, match="dspk sorters install"):
        synapse.sort(tmp_path / "rec.bin", "mountainsort5")


def test_install_checks_the_download(tmp_path, monkeypatch):
    import hashlib

    from dspk import _sorters

    monkeypatch.setenv("DSPK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DSPK_SORTERS_RELEASE_URL", (tmp_path / "release").as_uri())
    monkeypatch.setattr(_sorters, "_TARGETS", {(_sorters.platform.system(), _sorters.platform.machine()): "here"})
    folder = tmp_path / "release" / f"v{dspk.__version__}"
    folder.mkdir(parents=True)
    data = b"a program"
    asset = {"file": "dspk-sort-ms5-here", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (folder / "dspk-sort-ms5-manifest.json").write_text(json.dumps({"version": dspk.__version__, "assets": {"here": asset}}))
    (folder / "dspk-sort-ms5-here").write_bytes(b"tampered!")
    with pytest.raises(RuntimeError, match="does not match"):
        synapse.sorting.install("mountainsort5")
    (folder / "dspk-sort-ms5-here").write_bytes(data)
    [path] = synapse.sorting.install("mountainsort5")
    assert path.read_bytes() == data


def test_parameters_are_a_dict_that_explains_itself_and_goes_back_in(program, tmp_path):
    import copy
    import pickle

    record = program()
    params = synapse.sorting.parameters("kilosort4")
    assert params == {"threshold": 9, "bins": []}
    assert "0 changed" in str(params)
    params["threshold"] = 7.5
    with pytest.raises(KeyError, match="no parameter 'treshold'"):
        params["treshold"] = 1
    with pytest.raises(KeyError):
        params.update(nope=1)
    for same in (copy.copy(params), copy.deepcopy(params), params.copy(), pickle.loads(pickle.dumps(params))):
        assert same == params and same.changed() == {"threshold": 7.5}
    assert json.loads(json.dumps(params)) == {"threshold": 7.5, "bins": []}
    text = str(params)
    assert "1 changed" in text and "* threshold" in text and "(default: 9)" in text
    assert "<b" not in params._repr_html_() and "threshold" in params._repr_html_()

    synapse.sort(tmp_path / "rec.bin", params=params, bins=[3])
    args = json.loads(record.read_text())
    assert args[2] == "kilosort4" and "--threshold=7.5" in args and "--bins=3" in args
    params.reset()
    assert params.changed() == {}
    with pytest.raises(ValueError, match="kilosort4's parameters, not emusort's"):
        synapse.sort(tmp_path / "rec.bin", "emusort", params=params, output=tmp_path / "o.sorting.zarr")
