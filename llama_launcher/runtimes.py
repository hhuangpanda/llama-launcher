"""Engine executables: locating them, reading their version and (for llama.cpp) flag table."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from dataclasses import dataclass, field

from llama_launcher.server_flags import HELP, VERSION

EXE_NAME = "llama-server.exe"
_FLAG_RE = re.compile(r"-{1,2}[A-Za-z0-9][\w.-]*")


@dataclass
class HelpTable:
    """Maps every flag spelling to one canonical key; aliases and --no-x share it."""

    canon: dict[str, str] = field(default_factory=dict)
    takes_value: dict[str, bool] = field(default_factory=dict)

    def canonical(self, flag: str) -> str:
        return self.canon.get(flag, flag)

    def knows(self, flag: str) -> bool:
        return flag in self.canon

    def needs_value(self, flag: str) -> bool | None:
        key = self.canon.get(flag)
        return None if key is None else self.takes_value[key]


def parse_help(text: str) -> HelpTable:
    table = HelpTable()
    for line in text.splitlines():
        if not line.startswith("-"):
            continue
        names, pos = [], 0
        while True:
            m = _FLAG_RE.match(line, pos)
            if not m:
                break
            names.append(m.group())
            pos = m.end()
            sep = re.match(r",\s*", line[pos:])
            if not sep:
                break
            pos += sep.end()
        if not names:
            continue
        rest = line[pos:]
        takes_value = bool(re.match(r" \S", rest))
        longs = [n for n in names if n.startswith("--") and not n.startswith("--no-")]
        key = longs[0] if longs else names[0]
        table.takes_value[key] = takes_value
        for n in names:
            table.canon.setdefault(n, key)
        # --x and --no-x: the negation never takes a value
        for n in names:
            if n.startswith("--no-") and ("--" + n[5:]) in names:
                table.canon[n] = key
    return table


@dataclass(frozen=True)
class VersionInfo:
    version: str
    build: int | None
    commit: str

    def label(self) -> str:
        if self.build is not None:
            b = f"b{self.build}"
            return f"{b} ({self.commit})" if self.commit else b
        if self.version and self.version != "unknown":
            return self.version
        return "unknown build"


def parse_version(text: str) -> VersionInfo:
    m = re.search(r"version:\s*(\S+)\s*\(build\s*(\d+),\s*commit\s*([0-9a-f]+)\)", text)
    if m:
        return VersionInfo(m.group(1), int(m.group(2)), m.group(3))
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", text)  # older builds: "version: 1234 (abc)"
    if m:
        return VersionInfo(m.group(1), int(m.group(1)), m.group(2))
    return VersionInfo("unknown", None, "")


@dataclass
class Runtime:
    name: str
    path: str  # folder holding the engine executable (or the executable itself)
    command_prefix: list[str] | None = None  # tests: [python, fake_server.py]
    engine: str = "llamacpp"

    @property
    def _engine(self):
        from llama_launcher.engines import get_engine

        return get_engine(self.engine)

    @property
    def exe(self) -> str:
        found = self._engine.find_exe(self.path)
        return found or os.path.join(self.path, self._engine.exe_names[0])

    def command(self) -> list[str]:
        return list(self.command_prefix) if self.command_prefix else [self.exe]

    def check(self) -> str | None:
        """Problem description, or None when usable."""
        if self.command_prefix:
            return None
        engine = self._engine
        if not os.path.exists(self.path):
            return f"runtime '{self.name}': folder not found: {self.path}"
        if engine.find_exe(self.path) is None:
            return f"runtime '{self.name}': {engine.exe_hint()} not found in {self.path}"
        return None


@dataclass
class RuntimeInfo:
    version: VersionInfo
    help_table: HelpTable


class RuntimeProbe:
    """Runs --version (and --help where the engine parses one) once per executable;
    re-run when its mtime changes."""

    def __init__(self):
        self._cache: dict[tuple, RuntimeInfo] = {}
        self._lock = threading.Lock()
        self._inflight: dict[tuple, threading.Lock] = {}
        self.runs = 0

    def _sig(self, rt: Runtime) -> tuple:
        cmd = rt.command()
        target = cmd[-1] if rt.command_prefix else rt.exe
        try:
            mtime = os.stat(target).st_mtime_ns
        except OSError:
            mtime = None
        return (tuple(cmd), rt.engine, mtime)

    def info(self, rt: Runtime) -> RuntimeInfo:
        from llama_launcher.engines import get_engine

        problem = rt.check()
        if problem:
            raise RuntimeError(problem)
        sig = self._sig(rt)
        with self._lock:
            if sig in self._cache:
                return self._cache[sig]
            sig_lock = self._inflight.setdefault(sig, threading.Lock())
        with sig_lock:
            with self._lock:
                if sig in self._cache:
                    return self._cache[sig]
            engine = get_engine(rt.engine)
            version = engine.parse_version(self._run(rt, *engine.version_args))
            help_table = engine.parse_help(self._run(rt, *engine.help_args)) if engine.help_args else HelpTable()
            result = RuntimeInfo(version, help_table)
            with self._lock:
                self.runs += 1
                self._cache[sig] = result
                self._inflight.pop(sig, None)
            return result

    @staticmethod
    def _run(rt: Runtime, *flags: str) -> str:
        try:
            r = subprocess.run(
                rt.command() + list(flags),
                capture_output=True,
                text=True,
                timeout=30,
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"runtime '{rt.name}': {' '.join(flags)} failed: {e}") from e
        return r.stdout + r.stderr


__all__ = [
    "EXE_NAME",
    "HELP",
    "VERSION",
    "HelpTable",
    "Runtime",
    "RuntimeInfo",
    "RuntimeProbe",
    "VersionInfo",
    "parse_help",
    "parse_version",
]
