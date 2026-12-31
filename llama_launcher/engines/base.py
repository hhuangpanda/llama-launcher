"""Engine adapter base: shared launch types, option schema, and build helpers."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from llama_launcher.args import ArgError, Flag, parse_text, reserved_in
from llama_launcher.config import ModelEntry, Profile, Settings
from llama_launcher.gguf import GGUFInfo
from llama_launcher.paths import norm
from llama_launcher.runtimes import HelpTable, Runtime, VersionInfo


@dataclass(frozen=True)
class ProfileKey:
    file: str  # normalized model path
    name: str

    @staticmethod
    def of(model: ModelEntry, profile: Profile) -> ProfileKey:
        return ProfileKey(norm(model.file), profile.name)


class Level(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass
class Diagnostic:
    level: Level
    message: str


class Diagnostics(list[Diagnostic]):
    def error(self, message: str) -> None:
        self.append(Diagnostic(Level.ERROR, message))

    def warn(self, message: str) -> None:
        self.append(Diagnostic(Level.WARNING, message))


@dataclass(frozen=True)
class Option:
    """One typed engine option. Its name is the dataclass attribute in the engine's options class."""

    key: str
    label: str
    flag: str | tuple[str, ...] = ""
    kind: str = "str"  # int | choice | str | path
    semantic: str = ""  # context, kv, slots, idle_mode, idle_seconds, threads, mmproj, ...
    choices: tuple[str, ...] = ()
    inherit: bool = False  # also a field of the engine's global options table
    help: str = ""
    minimum: int = 0
    maximum: int = 10_000_000
    step: int = 1
    scale: int = 1
    suffix: str = ""

    @property
    def flags(self) -> tuple[str, ...]:
        return (self.flag,) if isinstance(self.flag, str) else self.flag


@dataclass
class BuildRequest:
    settings: Settings
    model: ModelEntry
    profile: Profile
    runtime: Runtime | None
    help_table: HelpTable | None
    version: VersionInfo | None = None
    ctx_override: int | None = None
    get_info: Callable[[str], GGUFInfo] | None = None
    base_env: dict[str, str] | None = None
    runtime_name: str = ""


@dataclass
class BuildOutput:
    argv: list[str]
    env: dict[str, str]
    alias: str
    host: str
    port: int
    idle_mode: str
    idle_seconds: int
    api_key: str = ""
    key_file_flag: str = ""
    diagnostics: Diagnostics = field(default_factory=Diagnostics)


class Engine:
    id: str = ""
    label: str = ""  # human name, e.g. "llama.cpp"
    emoji: str = ""  # shown next to a profile's start action and in the Runtimes tab
    server_label: str = ""  # what diagnostics call the executable, e.g. "llama-server"
    exe_names: tuple[str, ...] = ()
    model_exts: tuple[str, ...] = ()
    options: tuple[Option, ...] = ()
    global_fields: tuple[str, ...] = ()  # option keys also present in [global.<engine>]
    context_key: str = "ctx_size"
    context_flags: tuple[str, ...] = ()
    default_ctx_from_model: bool = False  # True when omitting the context flag uses the model's trained context
    default_ctx_hint: str = "engine default"  # hint when context is inherited and not in global args
    kv_keys: tuple[str, ...] = ()
    mmproj_key: str | None = None
    uses_key_file: bool = False
    uses_scratch: bool = False
    supports_props: bool = False
    supports_metrics: bool = False
    health_path: str = "/health"
    env_strip: tuple[str, ...] = ()
    env_strip_prefixes: tuple[str, ...] = ()
    api_key_env: str = ""
    connection_flags: tuple[str, ...] = ()
    idle_flag: str = ""
    # Flags that are model/profile specific and must never be promoted to [global.<engine>] args.
    profile_only_flags: tuple[str, ...] = ()
    profile_only_prefixes: tuple[str, ...] = ()
    version_args: tuple[str, ...] = ("--version",)
    help_args: tuple[str, ...] | None = ("--help",)
    reserved: tuple[str, ...] = ()

    def option(self, key: str) -> Option | None:
        return next((o for o in self.options if o.key == key), None)

    def is_profile_only(self, flag: str) -> bool:
        return flag in self.profile_only_flags or flag.startswith(self.profile_only_prefixes)

    def global_options(self) -> tuple[Option, ...]:
        """Options shown in the engine's global block: idle fields plus inheritable ones."""
        keys = (*self.global_fields, "idle_mode", "idle_seconds")
        return tuple(o for k in keys if (o := self.option(k)))

    def context_option(self) -> Option:
        opt = self.option(self.context_key)
        assert opt is not None
        return opt

    def find_exe(self, folder: str) -> str | None:
        if os.path.isfile(folder):
            return folder
        for name in self.exe_names:
            p = os.path.join(folder, name)
            if os.path.isfile(p):
                return p
        return None

    def exe_hint(self) -> str:
        return " or ".join(self.exe_names)

    # probe
    def parse_version(self, text: str) -> VersionInfo:
        return VersionInfo("unknown", None, "")

    def parse_help(self, text: str) -> HelpTable:
        return HelpTable()

    def build(self, req: BuildRequest) -> BuildOutput:
        raise NotImplementedError


def resolve_runtime_name(settings: Settings, profile: Profile) -> str:
    if profile.runtime:
        return profile.runtime
    default = settings.default_runtimes.get(profile.engine, "")
    if default:
        return default
    runtimes = settings.runtimes_for(profile.engine)
    return runtimes[0].name if runtimes else ""


def listen_hosts(listen: str) -> list[str]:
    """Comma-separated listen list, as llama-server accepts."""
    return [h.strip() for h in (listen or "127.0.0.1").split(",") if h.strip()] or ["127.0.0.1"]


def connect_host(listen: str) -> str:
    hosts = listen_hosts(listen)
    if "127.0.0.1" in hosts or "0.0.0.0" in hosts:
        return "127.0.0.1"
    return hosts[0]


def stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".gguf", ".basalt"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return base


def ctx_label(n: int) -> str:
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def effective_idle(engine: Engine, settings: Settings, profile: Profile) -> tuple[str, int]:
    opts, g = profile.options, settings.global_for(engine.id)
    mode = getattr(opts, "idle_mode", "") or getattr(g, "idle_mode", "off")
    seconds = getattr(opts, "idle_seconds", 0) or getattr(g, "idle_seconds", 0)
    if mode != "off" and seconds <= 0:
        mode = "off"
    return mode, seconds


def field_flags(obj, mapping: dict[str, str], layer: str) -> list[Flag]:
    return [Flag(flag, str(value), layer) for attr, flag in mapping.items() if (value := getattr(obj, attr, 0))]


def raw_flags(
    engine: Engine,
    text: str,
    layer: str,
    help_table: HelpTable,
    runtime: Runtime | None,
    diags: Diagnostics,
) -> list[Flag]:
    """Flags typed into an args box, minus the ones the launcher manages; problems go to diags."""
    try:
        flags = parse_text(text, help_table, layer)
    except ArgError as e:
        diags.error(str(e))
        return []
    bad = reserved_in(flags, help_table, engine.reserved)
    for b in bad:
        diags.error(f"{layer}: {b} is managed by llama-launcher and can't be set here")
    keep = [f for f in flags if f.flag not in bad]
    if help_table.canon:
        for f in keep:
            if not help_table.knows(f.flag):
                diags.error(
                    f"{layer}: {f.flag} is not a flag of this {engine.server_label} build"
                    + (f" ({runtime.name})" if runtime else "")
                )
    return keep


def invalid_diags(model: ModelEntry, profile: Profile, diags: Diagnostics) -> None:
    opts = profile.options
    for msg in (*model.invalid.values(), *profile.invalid.values(), *getattr(opts, "invalid", {}).values()):
        diags.error(f"{msg} (fix it in the file or set it here)")


def check_files(diags: Diagnostics, items: list[tuple[str, str | None]]) -> None:
    for label, path in items:
        if path and not os.path.isfile(path):
            diags.error(f"{label} file not found: {path}")


def parse_env(entries: list[str]) -> dict[str, str]:
    """KEY=VALUE profile env entries to a dict; entries without a key or '=' are ignored."""
    out: dict[str, str] = {}
    for entry in entries:
        key, sep, value = entry.partition("=")
        if sep and key:
            out[key] = value
    return out


def build_env(
    engine: Engine,
    base_env: dict[str, str] | None,
    api_key: str = "",
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if base_env is None else base_env
    env = {k: v for k, v in source.items() if k not in engine.env_strip and not k.startswith(engine.env_strip_prefixes)}
    if extra:
        env.update(extra)
    if engine.api_key_env and api_key:
        env[engine.api_key_env] = api_key
    return env


def single_listen_host(engine: Engine, settings: Settings, diags: Diagnostics) -> str:
    """Listen address for engines whose server flag takes one host or host:port, not a list."""
    hosts = listen_hosts(settings.listen)
    if len(hosts) > 1:
        diags.error(
            f"{engine.server_label} listens on one address, but settings listen lists {', '.join(hosts)}; "
            "use a single host for this engine"
        )
    return hosts[0]
