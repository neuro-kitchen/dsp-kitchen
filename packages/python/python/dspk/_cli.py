"""The ``dspk`` command of the Python package: the desktop app and the sorter programs.

The full command line (recordings, pipelines, servers) is the Rust program ``dspk``.
"""

from __future__ import annotations

import argparse
import sys

import dspk
from dspk import _sorters

_COMMANDS = ("sorters", "app", "autotune")


def _install_sorters(version: str, force: bool) -> None:
    for program in _sorters.PROGRAMS:
        before = _sorters.installed_path(program, version).is_file()
        if not before or force:
            print(f"downloading {program} {version} from {_sorters.release_url(version)} ...")
        try:
            path = _sorters.install(program, version, force)
        except _sorters.InstallError as error:
            sys.exit(str(error))
        print(f"{program} {version} is installed: {path}" if before and not force else f"installed {path}")
    print("dspk-sort-kilosort is GPL-3.0 (Kilosort4, EMUsort); `<program> licenses` prints each program's texts")


def main(argv: list[str] | None = None) -> None:
    words = sys.argv[1:] if argv is None else argv
    if words and not words[0].startswith("-") and words[0] not in _COMMANDS:
        sys.exit(f"`dspk {words[0]}` is in the full command line: cargo install --path apps/cli, from a clone of dsp-kitchen")
    parser = argparse.ArgumentParser(prog="dspk", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"dspk {dspk.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    sorters = commands.add_parser("sorters", help="the sorter programs (one per sorter family)").add_subparsers(dest="action", required=True)
    install = sorters.add_parser("install", help="download and verify them for this version and platform")
    install.add_argument("--force", action="store_true", help="download again even when installed")
    sorters.add_parser("status", help="where they are installed")
    tune = commands.add_parser("autotune", help="tune this machine's devices ahead of time (a minute per GPU, longer on the CPU)")
    tune.add_argument("--runtime", help="one runtime; by default every runtime that can open a device")
    app = commands.add_parser("app", help="open the desktop app")
    app.add_argument("path", nargs="?", help="a recording to open")
    args = parser.parse_args(argv)
    if args.command == "app":
        try:
            dspk.app.open(args.path)
        except RuntimeError as error:
            sys.exit(str(error))
    elif args.command == "autotune":
        for runtime, result in dspk.runtime.autotune(runtime=args.runtime).items():
            print(f"{runtime}: {result['sizes']:.0f} sizes in {result['seconds']:.0f} s")
    elif args.action == "install":
        _install_sorters(dspk.__version__, args.force)
    else:
        for program, (_, sorts, _) in _sorters.PROGRAMS.items():
            path = _sorters.installed_path(program, dspk.__version__)
            print(f"{program}, {sorts}: {path} ({'installed' if path.is_file() else 'not installed: dspk sorters install'})")
