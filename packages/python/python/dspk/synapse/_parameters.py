"""A sorter's parameters as a dict that explains itself."""

from __future__ import annotations

import re
import shutil
import textwrap
from html import escape


def _shown(value) -> str:
    return "none" if value is None else repr(value)


class SorterParameters(dict):
    """The parameters of a sorter: a dict of each name's value, the defaults at first.

    Change values and give it to :func:`dspk.synapse.sort`. Printing it explains every parameter and
    marks what was changed. A name the sorter does not have is refused.

    Attributes
    ----------
    sorter : str
        The sorter they are for.
    """

    def __init__(self, sorter: str, described: list[dict]):
        super().__init__({p["name"]: p["default"] for p in described})
        self.sorter = sorter
        self._described = {p["name"]: p for p in described}

    def __setitem__(self, name, value) -> None:
        self._check(name, value)
        super().__setitem__(name, value)

    def _check(self, name, value) -> None:
        # Copying and unpickling fill the dict before its attributes are back
        described = self.__dict__.get("_described")
        if described is None:
            return
        if name not in described:
            raise KeyError(f"{self.sorter} has no parameter {name!r}; it takes {', '.join(sorted(described))}")
        choices = described[name].get("choices") or []
        if choices and value is not None and str(value) not in choices:
            raise ValueError(f"{name} is one of {', '.join(choices)}, not {value!r}")

    def update(self, *args, **kwargs) -> None:
        for name, value in dict(*args, **kwargs).items():
            self[name] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def copy(self) -> SorterParameters:
        new = SorterParameters(self.sorter, list(self._described.values()))
        dict.update(new, self)
        return new

    def __reduce__(self):
        return (_rebuilt, (self.sorter, list(self._described.values()), dict(self)))

    def __delitem__(self, name) -> None:
        raise TypeError(f"a parameter stays; reset({name!r}) gives it its default")

    def default(self, name: str):
        """The default of ``name``."""
        return self._described[name]["default"]

    def reset(self, name: str | None = None) -> None:
        """Gives ``name`` its default back (every parameter without a name)."""
        for n in self._described if name is None else [name]:
            dict.__setitem__(self, n, self.default(n))

    def changed(self) -> dict:
        """The parameters that are not their defaults, as a plain dict."""
        return {n: v for n, v in self.items() if n not in self._described or v != self._described[n]["default"]}

    def explain(self, name: str) -> str:
        """What ``name`` does."""
        return (self._described[name].get("help") or "").strip()

    def _rows(self):
        changed = self.changed()
        for name, value in self.items():
            p = self._described.get(name, {})
            about = re.sub(r"\[([\w:]+)\]", r"\1", (p.get("help") or "").replace("`", ""))  # links of the Rust docs
            about = " ".join(about.split())
            if p.get("choices"):
                about = f"{about} One of: {', '.join(p['choices'])}.".strip()
            if name in changed:
                about = f"{about} (default: {_shown(p.get('default'))})".strip()
            yield name in changed, name, _shown(value), about

    def __str__(self) -> str:
        rows = list(self._rows())
        wide_name = max((len(n) for _, n, _, _ in rows), default=0)
        wide_value = min(max((len(v) for _, _, v, _ in rows), default=0), 24)
        left = 2 + wide_name + 2 + wide_value + 2
        width = max(shutil.get_terminal_size((100, 24)).columns - left, 30)
        changed = sum(c for c, *_ in rows)
        lines = [f"{self.sorter}: {len(rows)} parameters, {changed} changed (marked *)"]
        for is_changed, name, value, about in rows:
            first, *rest = textwrap.wrap(about, width) or [""]
            head = f"{'*' if is_changed else ' '} {name:<{wide_name}}  {value:<{wide_value}}"
            if len(value) > wide_value:
                # A long value takes its own line
                lines.append(head)
                head = " " * (left - 2)
            lines.append(f"{head}  {first}".rstrip())
            lines += [" " * left + r for r in rest]
        return "\n".join(lines)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        body = "".join(
            f"<tr{' style=font-weight:bold' if c else ''}><td style='text-align:left'><code>{escape(n)}</code></td>"
            f"<td style='text-align:left'>{escape(v)}</td><td style='text-align:left'>{escape(a)}</td></tr>"
            for c, n, v, a in self._rows()
        )
        return (
            f"<table><caption>{escape(self.sorter)}: changed values are bold</caption>"
            f"<tr><th>Parameter</th><th>Value</th><th>What it does</th></tr>{body}</table>"
        )


def _rebuilt(sorter: str, described: list[dict], values: dict) -> SorterParameters:
    new = SorterParameters(sorter, described)
    dict.update(new, values)
    return new
