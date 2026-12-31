"""Pure-Python Windows named-pipe IPC client and shared CLI/RPC helpers (no Qt imports)."""

from __future__ import annotations

import ctypes
import getpass
import json
import os
import re
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass, field

from llama_launcher.config import DEFAULT_PROFILE, ModelEntry, Profile
from llama_launcher.launch import ModelRow, ProfileKey, stem
from llama_launcher.paths import norm

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_OPEN_EXISTING = 3
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

_ERROR_FILE_NOT_FOUND = 2
_ERROR_BROKEN_PIPE = 109
_ERROR_SEM_TIMEOUT = 121
_ERROR_PIPE_BUSY = 231
_ERROR_NO_DATA = 232
_ERROR_PIPE_NOT_CONNECTED = 233

_k32.CreateFileW.restype = wintypes.HANDLE
_k32.CreateFileW.argtypes = (
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
)
_k32.WaitNamedPipeW.restype = wintypes.BOOL
_k32.WaitNamedPipeW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD)
_k32.WriteFile.restype = wintypes.BOOL
_k32.WriteFile.argtypes = (wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID)
_k32.PeekNamedPipe.restype = wintypes.BOOL
_k32.PeekNamedPipe.argtypes = (
    wintypes.HANDLE,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.LPDWORD,
    wintypes.LPDWORD,
    wintypes.LPDWORD,
)
_k32.ReadFile.restype = wintypes.BOOL
_k32.ReadFile.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID)
_k32.CloseHandle.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = (wintypes.HANDLE,)


class IPCError(RuntimeError):
    """Base error for named-pipe communication."""


class ServerNotRunningError(IPCError):
    """Raised when no llama-launcher instance is listening on the pipe."""


class IPCTimeoutError(IPCError):
    """Raised when the running instance does not answer within the timeout."""


def pipe_name(name: str | None = None) -> str:
    return name or os.environ.get("LLAMA_LAUNCHER_PIPE") or f"llama-launcher-{getpass.getuser()}"


def pipe_path(name: str | None = None) -> str:
    return rf"\\.\pipe\{pipe_name(name)}"


def _open_pipe(path: str, connect_timeout: float) -> int:
    deadline = time.monotonic() + connect_timeout
    while True:
        handle = _k32.CreateFileW(path, _GENERIC_READ | _GENERIC_WRITE, 0, None, _OPEN_EXISTING, 0, None)
        if handle != _INVALID_HANDLE_VALUE:
            return handle
        err = ctypes.get_last_error()
        if err == _ERROR_FILE_NOT_FOUND:
            raise ServerNotRunningError("llama-launcher is not running")
        if err == _ERROR_PIPE_BUSY:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise IPCTimeoutError("timed out waiting for llama-launcher pipe")
            if not _k32.WaitNamedPipeW(path, min(remaining_ms, 500)):
                wait_err = ctypes.get_last_error()
                if wait_err == _ERROR_FILE_NOT_FOUND:
                    raise ServerNotRunningError("llama-launcher is not running")
                if wait_err != _ERROR_SEM_TIMEOUT:
                    raise IPCError(f"pipe error: {ctypes.WinError(wait_err)}")
            continue
        raise IPCError(f"couldn't connect to llama-launcher: {ctypes.WinError(err)}")


def _write_all(handle: int, data: bytes) -> None:
    view = memoryview(data)
    written = wintypes.DWORD()
    offset = 0
    while offset < len(view):
        chunk = bytes(view[offset:])
        if not _k32.WriteFile(handle, chunk, len(chunk), ctypes.byref(written), None):
            err = ctypes.get_last_error()
            raise IPCError(f"failed writing to llama-launcher pipe: {ctypes.WinError(err)}")
        offset += written.value


def _read_line(handle: int, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    buf = bytearray()
    avail = wintypes.DWORD()
    got = wintypes.DWORD()
    while True:
        if not _k32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
            err = ctypes.get_last_error()
            if err in (_ERROR_BROKEN_PIPE, _ERROR_NO_DATA, _ERROR_PIPE_NOT_CONNECTED):
                break
            raise IPCError(f"failed reading from llama-launcher pipe: {ctypes.WinError(err)}")
        if avail.value > 0:
            size = min(avail.value, 65536)
            raw = ctypes.create_string_buffer(size)
            if not _k32.ReadFile(handle, raw, size, ctypes.byref(got), None):
                err = ctypes.get_last_error()
                if err in (_ERROR_BROKEN_PIPE, _ERROR_NO_DATA, _ERROR_PIPE_NOT_CONNECTED):
                    break
                raise IPCError(f"failed reading from llama-launcher pipe: {ctypes.WinError(err)}")
            buf.extend(raw.raw[: got.value])
            nl = buf.find(b"\n")
            if nl >= 0:
                return bytes(buf[:nl])
        else:
            if time.monotonic() >= deadline:
                raise IPCTimeoutError("timed out waiting for reply from llama-launcher")
            time.sleep(0.02)
    nl = buf.find(b"\n")
    if nl >= 0:
        return bytes(buf[:nl])
    if buf:
        return bytes(buf)
    raise IPCError("llama-launcher closed the connection without replying")


def request(
    payload: dict,
    *,
    name: str | None = None,
    connect_timeout: float = 1.0,
    timeout: float = 10.0,
) -> dict:
    """Send a JSON request to the running llama-launcher instance and return the parsed JSON reply."""
    handle = _open_pipe(pipe_path(name), connect_timeout)
    try:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        _write_all(handle, raw)
        line = _read_line(handle, timeout)
    finally:
        _k32.CloseHandle(handle)
    try:
        reply = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise IPCError(f"invalid reply from llama-launcher: {e}") from e
    if not isinstance(reply, dict):
        raise IPCError("invalid reply from llama-launcher: expected JSON object")
    return reply


def is_running(name: str | None = None) -> bool:
    try:
        reply = request({"cmd": "ping"}, name=name, connect_timeout=0.3, timeout=1.0)
        return bool(reply.get("ok"))
    except IPCError:
        return False


# ---- shared IPC payload types ----


@dataclass
class ActiveProfile:
    id: str
    model: str
    name: str
    title: str
    alias: str
    engine: str
    engine_label: str
    runtime: str = ""
    version: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> ActiveProfile:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class StatusInfo:
    state: str = "stopped"
    headline: str = "Stopped"
    details: str = ""
    message: str = ""
    tray_running: bool = True
    active: bool = False
    busy: bool | None = None
    idle: bool = False
    pid: int | None = None
    port: int = 0
    base_url: str = ""
    log_path: str = ""
    external_ids: list[str] = field(default_factory=list)
    n_ctx: int | None = None
    vram_bytes: int | None = None
    stale: bool = False
    profile: ActiveProfile | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> StatusInfo:
        fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        if isinstance(fields.get("profile"), dict):
            fields["profile"] = ActiveProfile.from_dict(fields["profile"])
        return cls(**fields)


@dataclass
class ProfileInfo:
    id: str
    model: str
    file: str
    name: str
    engine: str
    engine_label: str
    runtime: str = ""
    version: str = ""
    runtime_error: str = ""
    ctx: int = 0
    ctx_source: str = "none"
    ctx_text: str = "engine default"
    exists: bool = True
    implicit: bool = False
    active: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ProfileInfo:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


# ---- shared CLI / RPC helpers ----

# Matches an integer token count ("32768") or optional binary unit suffix ("32k" -> 32*1024, "1m" -> 1024*1024).
_CTX_RE = re.compile(r"^(\d+)\s*([kKmM])?$")


def parse_ctx(value: str) -> int:
    """Parse a context size such as '32768', '32k', or '1m' into a positive token count."""
    m = _CTX_RE.match(value.strip())
    if not m:
        raise ValueError(f"invalid context size '{value}' (expected an integer like 32768 or shorthand like 32k)")
    n = int(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "k":
        n *= 1024
    elif unit == "m":
        n *= 1024 * 1024
    if n <= 0:
        raise ValueError(f"context size must be positive, got '{value}'")
    return n


def profile_id(model: ModelEntry, profile: Profile) -> str:
    """Canonical CLI identifier for a model/profile pair."""
    return f"{stem(model.file)}/{profile.name}"


def _match_rows_exact(rows: list[ModelRow], query: str) -> list[ModelRow]:
    q = query.strip()
    ql = q.lower()
    norm_q = norm(q) if (os.sep in q or "/" in q or ":" in q) else ""
    return [
        r
        for r in rows
        if stem(r.model.file).lower() == ql
        or os.path.basename(r.model.file).lower() == ql
        or (norm_q and norm(r.model.file) == norm_q)
    ]


def _match_rows(rows: list[ModelRow], query: str) -> list[ModelRow]:
    ql = query.strip().lower()
    for pool in ([r for r in rows if r.exists], rows):
        exact = _match_rows_exact(pool, query)
        if exact:
            return exact
        prefix = [r for r in pool if stem(r.model.file).lower().startswith(ql)]
        if prefix:
            return prefix
        sub = [r for r in pool if ql in stem(r.model.file).lower()]
        if sub:
            return sub
    return []


def _pick_model_profile(row: ModelRow) -> tuple[ModelRow, Profile]:
    if not row.exists:
        raise ValueError(f"model file is missing: {row.model.file}")
    profs = row.model.profiles
    if len(profs) == 1:
        return row, profs[0]
    default = next((p for p in profs if p.name.lower() in (DEFAULT_PROFILE, "default")), None)
    if default is not None:
        return row, default
    avail = ", ".join(profile_id(row.model, p) for p in profs)
    raise ValueError(f"model '{stem(row.model.file)}' has multiple profiles; specify one of: {avail}")


def resolve_profile(rows: list[ModelRow], target: str) -> tuple[ModelRow, Profile]:
    """Resolve a CLI profile target (<model>, <model>/<profile>, or unique <profile>) to (ModelRow, Profile).

    Raises ValueError with a helpful message on unknown, missing, or ambiguous targets.
    """
    raw = target.strip()
    if not raw:
        raise ValueError("profile target is empty")

    # Split '<model>/<profile>' (also tolerates ' / ' from status titles) unless it looks like a Windows drive path.
    if "/" in raw and not (len(raw) >= 2 and raw[1] == ":" and raw.lower().endswith((".gguf", ".basalt"))):
        model_part, profile_part = (part.strip() for part in raw.rsplit("/", 1))
        if not model_part or not profile_part:
            raise ValueError(f"invalid profile target '{target}' (expected <model>/<profile>)")
        matched = _match_rows(rows, model_part)
        if not matched:
            raise ValueError(f"no model matching '{model_part}'")
        if len(matched) > 1:
            names = ", ".join(stem(r.model.file) for r in matched)
            raise ValueError(f"ambiguous model '{model_part}': matches {names}")
        row = matched[0]
        prof = next((p for p in row.model.profiles if p.name.lower() == profile_part.lower()), None)
        if prof is None:
            avail = ", ".join(p.name for p in row.model.profiles)
            raise ValueError(f"model '{stem(row.model.file)}' has no profile '{profile_part}' (available: {avail})")
        if not row.exists:
            raise ValueError(f"model file is missing: {row.model.file}")
        return row, prof

    # No '/': 1) exact model stem/filename/path match (prefer existing models over missing entries).
    exact_models = _match_rows_exact([r for r in rows if r.exists], raw) or _match_rows_exact(rows, raw)
    if len(exact_models) > 1:
        names = ", ".join(stem(r.model.file) for r in exact_models)
        raise ValueError(f"ambiguous model '{raw}': matches {names}")
    if len(exact_models) == 1:
        return _pick_model_profile(exact_models[0])

    # 2) exact profile name match across existing models (takes precedence over fuzzy model substrings).
    by_profile = [(r, p) for r in rows if r.exists for p in r.model.profiles if p.name.lower() == raw.lower()]
    if len(by_profile) == 1:
        return by_profile[0]
    if len(by_profile) > 1:
        avail = ", ".join(profile_id(r.model, p) for r, p in by_profile)
        raise ValueError(f"profile name '{raw}' exists on multiple models; specify one of: {avail}")

    # 3) prefix/substring model match.
    matched = _match_rows(rows, raw)
    if len(matched) > 1:
        names = ", ".join(stem(r.model.file) for r in matched)
        raise ValueError(f"ambiguous model '{raw}': matches {names}")
    if len(matched) == 1:
        return _pick_model_profile(matched[0])

    raise ValueError(f"no model or profile matching '{raw}'")


def matches_running(target: str, rows: list[ModelRow], running_key: ProfileKey) -> bool:
    """True when target refers to running_key (by model/profile, model stem, or profile name)."""
    raw = target.strip()
    if not raw:
        return False
    run_stem = stem(running_key.file).lower()
    run_prof = running_key.name.lower()
    if "/" in raw:
        model_part, profile_part = (part.strip().lower() for part in raw.rsplit("/", 1))
        if model_part == run_stem and profile_part == run_prof:
            return True
    else:
        rl = raw.lower()
        # Allow stopping by the running model's stem/query even if that model has a default_profile,
        # unless target is the exact name of a different profile on that model.
        matched = _match_rows(rows, raw)
        if (
            len(matched) == 1
            and norm(matched[0].model.file) == running_key.file
            and not any(p.name.lower() == rl and p.name != running_key.name for p in matched[0].model.profiles)
        ):
            return True
        if rl == run_stem and not any(
            p.name.lower() == rl and p.name != running_key.name
            for r in rows
            if norm(r.model.file) == running_key.file
            for p in r.model.profiles
        ):
            return True
    try:
        row, prof = resolve_profile(rows, raw)
        return ProfileKey.of(row.model, prof) == running_key
    except ValueError:
        return False
