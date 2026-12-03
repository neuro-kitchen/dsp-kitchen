"""Spike sorting with dspk's sorters, each a separate program (Kilosort4 and EMUsort are GPL-3.0, so
they are not part of this package): :func:`install` downloads them once, :func:`sort` runs one on a
recording file, :func:`parameters` lists what one takes."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import dspk
from dspk import _sorters
from dspk.synapse._parameters import SorterParameters
from dspk.synapse.io import Sorting

__all__ = ["SorterError", "SorterParameters", "install", "parameters", "sort", "sorters"]

PathLike = str | os.PathLike


class SorterError(RuntimeError):
    """A sorter is not installed, or its run failed."""


def sorters() -> dict[str, bool]:
    """Every sorter, and whether its program is here.

    Returns
    -------
    dict of str to bool
    """
    return {
        s: _sorters.locate(program, dspk.__version__) is not None
        for program, (names, _, _) in _sorters.PROGRAMS.items()
        for s in names
    }


def install(sorter: str | None = None, *, force: bool = False) -> list[Path]:
    """Downloads this version's sorter programs from its GitHub release, checked by SHA-256.

    Parameters
    ----------
    sorter : str, optional
        Only the program that runs this one (``"kilosort4"``); by default every program.
    force : bool
        Download again what is installed.

    Returns
    -------
    list of pathlib.Path
        The programs.

    Raises
    ------
    RuntimeError
        When one cannot be downloaded, or is not released for this computer.
    """
    programs = list(_sorters.PROGRAMS) if sorter is None else [_sorters.program_of(sorter)]
    return [_sorters.install(p, dspk.__version__, force) for p in programs]


def _program(sorter: str) -> Path:
    program = _sorters.program_of(sorter)
    path = _sorters.locate(program, dspk.__version__)
    if path is None:
        raise SorterError(f'{sorter} is not installed: dspk.synapse.sorting.install("{sorter}"), or `dspk sorters install`')
    return path


def _start_error(program: Path, error: OSError) -> SorterError:
    return SorterError(f"{program} could not be started: {error}")


def parameters(sorter: str) -> SorterParameters:
    """The parameters of ``sorter`` as a dict of its defaults, to change and give to :func:`sort`.

    Printing it explains every parameter.

    Parameters
    ----------
    sorter : str
        ``"kilosort4"``, ``"emusort"``, ``"mountainsort5"``, ``"spykingcircus2"`` or ``"tridesclous2"``.

    Returns
    -------
    SorterParameters

    Raises
    ------
    ValueError
        For a sorter dspk does not have.
    RuntimeError
        When its program is not installed or does not answer.

    Examples
    --------
    >>> from dspk import synapse
    >>> params = synapse.sorting.parameters("kilosort4")  # doctest: +SKIP
    >>> print(params)  # doctest: +SKIP
    >>> params["th_learned"] = 8.0  # doctest: +SKIP
    >>> synapse.sort("session.ap.bin", params=params)  # doctest: +SKIP
    """
    program = _program(sorter)
    try:
        out = subprocess.run([str(program), "describe"], capture_output=True, encoding="utf-8", check=False)
    except OSError as error:
        raise _start_error(program, error) from error
    if out.returncode != 0:
        raise SorterError(f"{program.name} describe: {out.stderr.strip()}")
    document = json.loads(out.stdout)
    if document.get("interface") != 1:
        raise SorterError(f"{program.name} has interface {document.get('interface')} (this dspk reads 1): install it again")
    for described in document["sorters"]:
        if described["name"] == sorter:
            return SorterParameters(sorter, described["parameters"])
    raise SorterError(f"{program.name} does not run {sorter}")


def _text(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)) or (hasattr(value, "tolist") and getattr(value, "ndim", 0)):
        return ",".join(_text(v) for v in value)
    return str(value)


def _beside(recording: Path, sorter: str) -> Path:
    stem = recording.name
    for end in (".zarr", ".bin", ".cbin", ".nwb"):
        stem = stem.removesuffix(end)
    return recording.with_name(f"{stem}.{sorter}.sorting.zarr")


def _flags(sorter: str, params: dict | None, given: dict) -> list[str]:
    if isinstance(params, SorterParameters) and params.sorter != sorter:
        raise ValueError(f"these are {params.sorter}'s parameters, not {sorter}'s")
    # Defaults are the program's own: only what was changed is said
    changed = params.changed() if isinstance(params, SorterParameters) else dict(params or {})
    changed.update(given)
    if not changed:
        return []
    known = parameters(sorter)
    unknown = [name for name in changed if name not in known]
    if unknown:
        raise TypeError(f"{sorter} has no parameter {', '.join(unknown)}; it takes {', '.join(sorted(known))}")
    # One word each (`--flag=value`): a negative number is not read as a flag
    return [f"{known._described[name]['flag']}={_text(value)}" for name, value in changed.items()]


def sort(
    recording: PathLike,
    sorter: str | None = None,
    *,
    params: dict | None = None,
    output: PathLike | None = None,
    probe: str | None = None,
    probe_file: PathLike | None = None,
    source: str | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    bad_channels: list[int] | None = None,
    runtime: str | None = None,
    progress: Callable[[dict], None] | None = None,
    **changes,
) -> Sorting:
    """Sorts a recording file and returns the sorting, also saved at ``output``.

    Parameters
    ----------
    recording : str or os.PathLike
        A recording dspk opens: SpikeGLX ``.bin`` / ``.cbin``, raw ``.bin`` with its ``.meta``, NWB or Zarr.
    sorter : str
        ``"kilosort4"``, ``"emusort"``, ``"mountainsort5"``, ``"spykingcircus2"`` or ``"tridesclous2"``; by
        default the one ``params`` is for, else ``"kilosort4"``.
    params : dict, optional
        The sorter's parameters: :func:`parameters` with your changes, or a plain dict of the ones you change.
    output : str or os.PathLike, optional
        Where the sorting is saved; by default ``<name>.<sorter>.sorting.zarr`` beside the recording, as the app does.
    probe : str, optional
        A probe preset; by default the geometry the recording carries.
    probe_file : str or os.PathLike, optional
        A probe file (probeinterface or Kilosort 4) instead of a preset.
    source : str, optional
        The source within the file; by default the largest electrical one.
    start_sec, duration_sec : float, optional
        The part to sort, in seconds; by default all of it.
    bad_channels : list of int, optional
        Channels left out.
    runtime : str, optional
        ``"cuda"``, ``"wgpu"``, ``"hip"`` or ``"cpu"``; by default the first that works here.
    progress : callable, optional
        Called with each progress event, a dict with ``stage``, ``step``, ``steps``, ``done``, ``total``, ``unit``.
    **changes
        Single parameters, as ``n_templates=6``; these win over ``params``.

    Returns
    -------
    Sorting

    Raises
    ------
    FileNotFoundError
        When the recording does not exist.
    FileExistsError
        When there is something at ``output`` already.
    TypeError
        For a parameter the sorter does not have.
    ValueError
        For a sorter dspk does not have, ``params`` of another sorter, or both ``probe`` and ``probe_file``.
    RuntimeError
        When the sorter is not installed or its run failed (what it said is in the message).

    Examples
    --------
    >>> from dspk import synapse
    >>> synapse.sorting.install("kilosort4")  # doctest: +SKIP
    >>> sorting = synapse.sort("session.ap.bin", "kilosort4", duration_sec=60)  # doctest: +SKIP
    """
    if sorter is None:
        sorter = params.sorter if isinstance(params, SorterParameters) else "kilosort4"
    program = _program(sorter)
    recording = Path(recording)
    if not recording.exists():
        raise FileNotFoundError(recording)
    if probe is not None and probe_file is not None:
        raise ValueError("give probe or probe_file, not both")
    output = _beside(recording, sorter) if output is None else Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists: remove it, or save to another output")
    command = [str(program), "--progress", "json"]
    if runtime is not None:
        command += ["--runtime", runtime]
    command += [sorter, f"--output={output}"]
    options = {
        "--source": source, "--probe": probe, "--probe-file": probe_file, "--start-sec": start_sec,
        "--duration-sec": duration_sec, "--bad-channels": bad_channels or None,
    }
    command += [f"{flag}={_text(value)}" for flag, value in options.items() if value is not None]
    command += _flags(sorter, params, changes)
    command += ["--", str(recording)]
    _run(program, command, progress)
    if not output.exists():
        raise SorterError(f"{program.name} ended without writing {output}")
    return Sorting.load(output)


def _run(program: Path, command: list[str], progress: Callable[[dict], None] | None) -> None:
    failed = None
    # Its log goes to a file: a full pipe would stop it
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, encoding="utf-8", errors="replace")
        except OSError as error:
            raise _start_error(program, error) from error
        with process:
            try:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue  # what it prints for people
                    if not isinstance(event, dict):
                        continue
                    if event.get("event") == "error":
                        failed = event.get("message")
                    elif event.get("event") == "progress" and progress is not None:
                        progress({k: v for k, v in event.items() if k != "event"})
                process.wait()
            except BaseException:
                # Stopped here (Ctrl+C, or `progress` raised): the sorter stops too
                process.kill()
                raise
        if process.returncode != 0 or failed is not None:
            log.seek(0)
            said = log.read().decode("utf-8", "replace").strip().splitlines()[-5:]
            raise SorterError(failed or "\n".join(said) or f"{program.name} ended with status {process.returncode}")
