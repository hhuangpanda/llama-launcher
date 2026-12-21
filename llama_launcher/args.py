"""Tokenizing raw argument strings and merging layered flags (pure)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llama_launcher.runtimes import HelpTable
from llama_launcher.server_flags import RESERVED

_NUMBER = re.compile(r"^-\d|^-\.\d")


class ArgError(ValueError):
    pass


def tokenize(text: str) -> list[str]:
    """Split like a shell, but keep backslashes literal (Windows paths).
    Single quotes are fully literal; inside double quotes \\" is a quote."""
    tokens: list[str] = []
    cur: list[str] = []
    in_token = False
    i, n = 0, len(text or "")
    while i < n:
        c = text[i]
        if c.isspace():
            if in_token:
                tokens.append("".join(cur))
                cur, in_token = [], False
            i += 1
        elif c in "'\"":
            end = i + 1
            buf = []
            while end < n and text[end] != c:
                if c == '"' and text[end] == "\\" and end + 1 < n and text[end + 1] == '"':
                    buf.append('"')
                    end += 2
                    continue
                buf.append(text[end])
                end += 1
            if end >= n:
                raise ArgError(f"unclosed {c} quote starting at position {i + 1}")
            cur.extend(buf)
            in_token = True
            i = end + 1
        else:
            cur.append(c)
            in_token = True
            i += 1
    if in_token:
        tokens.append("".join(cur))
    return tokens


@dataclass
class Flag:
    flag: str
    value: str | None
    layer: str = ""


def _is_flag(tok: str) -> bool:
    return tok.startswith("-") and len(tok) > 1 and not _NUMBER.match(tok)


def parse(tokens: list[str], help_table: HelpTable, layer: str = "") -> list[Flag]:
    out: list[Flag] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not _is_flag(tok):
            raise ArgError(f"{layer}: unexpected value '{tok}' (no flag before it)")
        if tok.startswith("--") and "=" in tok:
            name, val = tok.split("=", 1)
            out.append(Flag(name, val, layer))
            i += 1
            continue
        needs = help_table.needs_value(tok)
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if needs is True or (needs is None and nxt is not None and not _is_flag(nxt)):
            if nxt is None:
                raise ArgError(f"{layer}: {tok} needs a value")
            out.append(Flag(tok, nxt, layer))
            i += 2
        else:
            out.append(Flag(tok, None, layer))
            i += 1
    return out


def parse_text(text: str, help_table: HelpTable, layer: str) -> list[Flag]:
    try:
        return parse(tokenize(text), help_table, layer)
    except ArgError as e:
        msg = str(e)
        raise ArgError(msg if msg.startswith(layer) else f"{layer}: {msg}") from None


def _quote(v: str) -> str:
    if v and not any(c.isspace() or c in "'\"" for c in v):
        return v
    return f"'{v}'" if "'" not in v else '"' + v.replace('"', '\\"') + '"'


def join_flags(flags: list[Flag]) -> str:
    """Flags back to an args string that tokenize() reads the same way."""
    return " ".join(f.flag if f.value is None else f"{f.flag} {_quote(f.value)}" for f in flags)


def flag_value(text: str, flag: str, help_table: HelpTable) -> str | None:
    """The last value of flag in an args string; None when absent or unparsable."""
    try:
        flags = parse(tokenize(text), help_table)
    except ArgError:
        return None
    hits = [f for f in flags if help_table.canonical(f.flag) == help_table.canonical(flag)]
    return (hits[-1].value or "") if hits else None


def drop_flag(text: str, flag: str, help_table: HelpTable) -> str:
    """text without flag (any spelling); unchanged when it doesn't parse or has no such flag."""
    try:
        flags = parse(tokenize(text), help_table)
    except ArgError:
        return text
    keep = [f for f in flags if help_table.canonical(f.flag) != help_table.canonical(flag)]
    return text if len(keep) == len(flags) else join_flags(keep)


def reserved_in(flags: list[Flag], help_table: HelpTable, reserved: tuple[str, ...] = RESERVED) -> list[str]:
    res = {help_table.canonical(r) for r in reserved}
    return [f.flag for f in flags if help_table.canonical(f.flag) in res]


class Merger:
    """Ordered flag set; a later flag replaces any earlier spelling of the same canonical flag."""

    def __init__(self, help_table: HelpTable):
        self.help_table = help_table
        self._items: dict[str, Flag] = {}

    def add(self, flags: list[Flag]) -> None:
        for f in flags:
            self._items[self.help_table.canonical(f.flag)] = f

    def remove(self, flag: str) -> bool:
        return self._items.pop(self.help_table.canonical(flag), None) is not None

    def get(self, flag: str) -> Flag | None:
        return self._items.get(self.help_table.canonical(flag))

    def flags(self) -> list[Flag]:
        return list(self._items.values())

    def argv(self) -> list[str]:
        out: list[str] = []
        for f in self._items.values():
            out.append(f.flag)
            if f.value is not None:
                out.append(f.value)
        return out


def format_argv(argv: list[str]) -> str:
    """Readable one-line command for logs and the preview box."""

    def q(a: str) -> str:
        return f'"{a}"' if (not a or any(c.isspace() for c in a)) else a

    return " ".join(q(a) for a in argv)
