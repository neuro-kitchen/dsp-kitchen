"""The sorter programs (one per sorter family, separate processes): where they are, and installing
the ones of this version from its GitHub release, each checked against the release's manifest."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import sys
import tempfile
import urllib.request
from pathlib import Path

# Each program: the sorters it runs, what `dspk sorters status` says, the variable naming another build
PROGRAMS = {
    "dspk-sort-kilosort": (("kilosort4", "emusort"), "Kilosort4, EMUsort (GPL-3.0)", "DSPK_SORT_KILOSORT_BIN"),
    "dspk-sort-ms5": (("mountainsort5",), "MountainSort 5 (Apache-2.0)", "DSPK_SORT_MS5_BIN"),
    "dspk-sort-si": (("spykingcircus2", "tridesclous2"), "SpyKING CIRCUS 2, Tridesclous 2 (MIT OR Apache-2.0)", "DSPK_SORT_SI_BIN"),
}
_RELEASES = "https://github.com/neuro-kitchen/dsp-kitchen/releases/download"
_TARGETS = {
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("Windows", "AMD64"): "x86_64-pc-windows-msvc",
    ("Darwin", "arm64"): "aarch64-apple-darwin",
}


class InstallError(RuntimeError):
    """A sorter program could not be installed."""


def data_dir() -> Path:
    named = os.environ.get("DSPK_DATA_DIR", "").strip()
    if named:
        return Path(named)
    system = platform.system()
    if system == "Windows":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "dspk"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "dspk"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "dspk"


def _file_name(program: str) -> str:
    return program + (".exe" if platform.system() == "Windows" else "")


def installed_path(program: str, version: str) -> Path:
    return data_dir() / "sorters" / version / _file_name(program)


def program_of(sorter: str) -> str:
    """The program that runs ``sorter``."""
    for program, (sorters, _, _) in PROGRAMS.items():
        if sorter in sorters:
            return program
    known = ", ".join(s for sorters, _, _ in PROGRAMS.values() for s in sorters)
    raise ValueError(f"unknown sorter {sorter!r}; dspk has {known}")


def locate(program: str, version: str) -> Path | None:
    """``program``: the one its variable names, else next to this Python, else the installed one."""
    named = os.environ.get(PROGRAMS[program][2], "").strip()
    if named:
        return Path(named)
    for path in (Path(sys.executable).parent / _file_name(program), installed_path(program, version)):
        if path.is_file():
            return path
    return None


def release_url(version: str) -> str:
    base = os.environ.get("DSPK_SORTERS_RELEASE_URL", "").strip() or _RELEASES
    return f"{base.rstrip('/')}/v{version}"


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:  # https, or a URL the user set
        return response.read()


def install(program: str, version: str, force: bool = False) -> Path:
    """Installs ``program`` of ``version`` (again with ``force``); where it is."""
    dest = installed_path(program, version)
    if dest.is_file() and not force:
        return dest
    target = _TARGETS.get((platform.system(), platform.machine()))
    if target is None:
        raise InstallError(f"no {program} build is released for {platform.system()} {platform.machine()}")
    base = release_url(version)
    manifest_file = f"{program}-manifest.json"
    try:
        manifest = json.loads(_fetch(f"{base}/{manifest_file}"))
        if manifest.get("version") != version:
            raise InstallError(f"{base}/{manifest_file} describes version {manifest.get('version')}, not {version}")
        asset = manifest["assets"].get(target)
        if asset is None:
            raise InstallError(f"release v{version} has no {program} build for {target}")
        data = _fetch(f"{base}/{Path(asset['file']).name}")
    except OSError as error:
        raise InstallError(f"{program} {version} could not be downloaded from {base}: {error}") from error
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != asset["size"] or digest.lower() != asset["sha256"].lower():
        raise InstallError(f"the download does not match the release manifest (SHA-256 {digest}, {len(data)} bytes)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        out.write(data)
    os.chmod(out.name, os.stat(out.name).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.replace(out.name, dest)
    return dest
