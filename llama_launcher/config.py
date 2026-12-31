"""settings.toml and profiles.toml: typed views plus comment-preserving saves."""

from __future__ import annotations

import re
from dataclasses import MISSING, Field, dataclass, field, fields
from enum import StrEnum
from pathlib import Path

import tomlkit
from tomlkit.items import AoT

from llama_launcher.paths import norm, read_text, replace_file

SCHEMA_VERSION = 2
DEFAULT_PROFILE = "default_profile"
DEFAULT_ENGINE = "llamacpp"
ENGINE_IDS = ("llamacpp", "basalt", "rustingstrata")
DEFAULT_IDLE_SECONDS = 3600


class IdleMode(StrEnum):
    SLEEP = "sleep"
    STOP = "stop"
    UNLOAD = "unload"
    OFF = "off"


# Each engine has its own idle modes; the launcher translates them to that engine's flags.
IDLE_MODES = {
    "llamacpp": (IdleMode.SLEEP.value, IdleMode.STOP.value, IdleMode.OFF.value),
    "basalt": (IdleMode.UNLOAD.value, IdleMode.OFF.value),
    "rustingstrata": (IdleMode.UNLOAD.value, IdleMode.OFF.value),
}
CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
BASALT_KV_TYPES = ("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8")
STRATA_KV_TYPES = ("f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2")


class ConfigError(ValueError):
    pass


def section(toml_key: str, factory):
    """A field stored as a nested TOML table or array of tables, parsed and saved by its owner."""
    return field(default_factory=factory, metadata={"toml": toml_key})


def invalid_values():
    """Key -> problem for values in the file that couldn't be used; in memory only, never saved.
    The entry can't launch while one is left, and saving keeps the value in the file."""
    return field(default_factory=dict, compare=False, repr=False, metadata={"memory": True})


def _scalars(cls) -> dict[str, Field]:
    return {f.name: f for f in fields(cls) if "toml" not in f.metadata and "memory" not in f.metadata}


def _sections(cls) -> set[str]:
    return {f.metadata["toml"] for f in fields(cls) if "toml" in f.metadata}


@dataclass
class RuntimeEntry:
    name: str
    path: str
    engine: str = DEFAULT_ENGINE


@dataclass
class EngineGlobalOptions:
    idle_mode: str = IdleMode.OFF.value
    idle_seconds: int = DEFAULT_IDLE_SECONDS
    args: str = ""


@dataclass
class LlamaGlobalOptions(EngineGlobalOptions):
    idle_mode: str = IdleMode.SLEEP.value
    cache_type_k: str = ""
    cache_type_v: str = ""


@dataclass
class BasaltGlobalOptions(EngineGlobalOptions):
    idle_mode: str = IdleMode.UNLOAD.value
    kv: str = ""


@dataclass
class StrataGlobalOptions(EngineGlobalOptions):
    idle_mode: str = IdleMode.UNLOAD.value
    kv: str = ""


GLOBAL_OPTIONS = {
    "llamacpp": LlamaGlobalOptions,
    "basalt": BasaltGlobalOptions,
    "rustingstrata": StrataGlobalOptions,
}


@dataclass
class LlamaOptions:
    ctx_size: int = 0
    cache_type_k: str = ""
    cache_type_v: str = ""
    slots: int = 0
    idle_mode: str = ""
    idle_seconds: int = 0
    draft: str = ""
    lora: str = ""
    spec_type: str = ""  # "" inherits from args, "auto" passes none, else the --spec-type value
    mmproj: str = ""
    invalid: dict[str, str] = invalid_values()


@dataclass
class BasaltOptions:
    context: int = 0
    kv: str = ""
    slots: int = 0
    idle_mode: str = ""
    idle_seconds: int = 0
    invalid: dict[str, str] = invalid_values()


@dataclass
class StrataOptions:
    context: int = 0
    kv: str = ""
    slots: int = 0
    threads: int = 0
    mmproj: str = ""
    idle_mode: str = ""
    idle_seconds: int = 0
    invalid: dict[str, str] = invalid_values()


PROFILE_OPTIONS = {
    "llamacpp": LlamaOptions,
    "basalt": BasaltOptions,
    "rustingstrata": StrataOptions,
}


@dataclass
class Settings:
    schema: int = SCHEMA_VERSION
    port: int = 9931
    listen: str = "127.0.0.1"
    api_key: str = ""
    launch_at_startup: bool = False
    model_folders: list[str] = field(default_factory=list)
    default_runtimes: dict[str, str] = section("default_runtimes", dict)
    global_llamacpp: LlamaGlobalOptions = section("global", LlamaGlobalOptions)
    global_basalt: BasaltGlobalOptions = section("global", BasaltGlobalOptions)
    global_rustingstrata: StrataGlobalOptions = section("global", StrataGlobalOptions)
    runtimes: list[RuntimeEntry] = section("runtimes", list)

    def runtime(self, name: str) -> RuntimeEntry | None:
        return next((r for r in self.runtimes if r.name == name), None)

    def runtimes_for(self, engine: str) -> list[RuntimeEntry]:
        return [r for r in self.runtimes if r.engine == engine]

    def global_for(self, engine: str) -> EngineGlobalOptions:
        return getattr(self, f"global_{engine}") if engine in ENGINE_IDS else self.global_llamacpp


@dataclass
class Profile:
    name: str = DEFAULT_PROFILE
    engine: str = DEFAULT_ENGINE
    alias: str = ""
    runtime: str = ""
    args: str = ""
    unset: list[str] = field(default_factory=list)
    env: list[str] = field(default_factory=list)
    llamacpp: LlamaOptions = section("llamacpp", LlamaOptions)
    basalt: BasaltOptions = section("basalt", BasaltOptions)
    rustingstrata: StrataOptions = section("rustingstrata", StrataOptions)
    invalid: dict[str, str] = invalid_values()

    @property
    def options(self) -> LlamaOptions | BasaltOptions | StrataOptions:
        return getattr(self, self.engine) if self.engine in ENGINE_IDS else self.llamacpp


@dataclass
class ModelEntry:
    file: str
    profiles: list[Profile] = section("profiles", list)
    invalid: dict[str, str] = invalid_values()

    def profile(self, name: str) -> Profile | None:
        return next((p for p in self.profiles if p.name == name), None)


_DEFAULT_SETTINGS_TEXT = """\
# llama-launcher settings. Edited by the app; hand edits are picked up automatically.
schema = 2
port = 9931
listen = "127.0.0.1"   # "0.0.0.0" to listen on the LAN
api_key = ""           # empty = no key
launch_at_startup = false
model_folders = []

[global.llamacpp]
idle_mode = "sleep"    # sleep | stop | off
idle_seconds = 3600
args = ""

[global.basalt]
kv = "int8"
idle_mode = "unload"   # unload | off
idle_seconds = 3600
args = ""

[global.rustingstrata]
kv = "q8"
idle_mode = "unload"   # unload | off
idle_seconds = 3600
args = ""
"""
_DEFAULT_PROFILES_TEXT = """\
# llama-launcher profiles: one [[models]] per model file, each with one or more [[models.profiles]].
# Profile fields left out inherit from [global.<engine>] in settings.toml.
schema = 2
"""


def _default(f):
    return f.default_factory() if f.default_factory is not MISSING else f.default


def _fill(cls, table, where: str, problems: list[str]) -> tuple:
    """Typed scalar fields of cls from a TOML table; its sections are left to the caller.
    Unknown keys are reported and skipped. Returns (obj, {key: problem}) for values of the wrong type,
    which are left at their defaults."""
    kwargs, bad = {}, {}
    known, nested = _scalars(cls), _sections(cls)
    for key, value in table.items():
        if key in nested:
            continue
        if key not in known:
            problems.append(f"{where}: unknown key '{key}', ignored")
            continue
        d = _default(known[key])
        typ = str if d is MISSING else type(d)
        if (typ is int and isinstance(value, bool)) or not isinstance(value, typ):
            bad[key] = f"{where}: '{key}' must be {typ.__name__}, got {type(value).__name__}"
            continue
        kwargs[key] = value
    return cls(**kwargs), bad


def _check_choices(name: str, value: str, allowed: tuple[str, ...], where: str) -> str:
    return f"{where}: {name} '{value}' is not one of {', '.join(allowed)}"


def _check_options(engine: str, obj, where: str, allow_empty: bool) -> dict[str, str]:
    """{key: problem} for idle, cache, and other engine option values out of range or choice."""
    bad = {}
    modes = IDLE_MODES.get(engine, ())
    if obj.idle_mode not in modes and not (allow_empty and obj.idle_mode == ""):
        bad["idle_mode"] = _check_choices("idle_mode", obj.idle_mode, modes, where)
    if "idle_seconds" in _scalars(type(obj)) and obj.idle_seconds < 0:
        bad["idle_seconds"] = f"{where}: idle_seconds must be >= 0"
    for k in ("cache_type_k", "cache_type_v"):
        if k in _scalars(type(obj)):
            v = getattr(obj, k)
            if v and v not in CACHE_TYPES:
                bad[k] = _check_choices(k, v, CACHE_TYPES, where)
    if engine == "basalt" and getattr(obj, "kv", "") and obj.kv not in BASALT_KV_TYPES:
        bad["kv"] = _check_choices("kv", obj.kv, BASALT_KV_TYPES, where)
    if engine == "rustingstrata" and getattr(obj, "kv", "") and obj.kv not in STRATA_KV_TYPES:
        bad["kv"] = _check_choices("kv", obj.kv, STRATA_KV_TYPES, where)
    for k in ("ctx_size", "context", "slots", "threads"):
        if k in _scalars(type(obj)) and getattr(obj, k) < 0:
            bad[k] = f"{where}: {k} must be >= 0"
    return bad


def _mark_invalid(obj, bad: dict[str, str], what: str, problems: list[str]) -> None:
    """A model, profile, or options block with bad values loads but can't launch; values stay at defaults in memory."""
    d = type(obj)() if not isinstance(obj, ModelEntry) else ModelEntry(obj.file)
    for key, msg in bad.items():
        setattr(obj, key, getattr(d, key))
        problems.append(f"{msg}; this {what} can't launch until it's fixed")
    obj.invalid = dict(bad)


def _raise_first(bad: dict[str, str]) -> None:
    if bad:
        raise ConfigError(next(iter(bad.values())))


def _runtime_ok(r) -> bool:
    return isinstance(r, dict) and bool(r.get("name")) and bool(r.get("path"))


def parse_settings(doc, where="settings.toml", problems: list[str] | None = None) -> Settings:
    problems = [] if problems is None else problems
    data = doc.unwrap() if hasattr(doc, "unwrap") else dict(doc)
    # A bad value here affects every profile, so it rejects the file instead of running on a default.
    s, bad = _fill(Settings, data, where, problems)
    _raise_first(bad)
    if not 1 <= s.port <= 65535:
        raise ConfigError(f"{where}: port must be 1-65535")

    default_runtimes = data.get("default_runtimes", {})
    if not isinstance(default_runtimes, dict):
        raise ConfigError(f"{where} [default_runtimes]: must be a table")
    for engine, name in default_runtimes.items():
        if engine not in ENGINE_IDS:
            problems.append(f"{where} [default_runtimes]: unknown engine '{engine}', ignored")
        elif not isinstance(name, str):
            problems.append(f"{where} [default_runtimes]: '{engine}' must be str, got {type(name).__name__}")
        else:
            s.default_runtimes[engine] = name

    globals_table = data.get("global", {})
    if not isinstance(globals_table, dict):
        raise ConfigError(f"{where} [global]: must be a table")
    for key in globals_table:
        if key not in ENGINE_IDS:
            problems.append(f"{where} [global]: unknown key '{key}', ignored")
    for engine in ENGINE_IDS:
        raw = globals_table.get(engine, {})
        if not isinstance(raw, dict):
            raise ConfigError(f"{where} [global.{engine}]: must be a table")
        gw = f"{where} [global.{engine}]"
        g, bad = _fill(GLOBAL_OPTIONS[engine], raw, gw, problems)
        _raise_first(bad)
        _raise_first(_check_options(engine, g, gw, allow_empty=False))
        setattr(s, f"global_{engine}", g)

    for i, r in enumerate(data.get("runtimes", [])):
        rw = f"{where}: runtimes[{i}]"
        if not _runtime_ok(r):
            problems.append(f"{rw} needs 'name' and 'path'; skipped")
        elif r.get("engine", DEFAULT_ENGINE) not in ENGINE_IDS:
            problems.append(f"{rw} has unknown engine '{r.get('engine')}'; skipped")
        elif s.runtime(str(r["name"])):
            problems.append(f"{rw} name '{r['name']}' is used twice; skipped")
        else:
            s.runtimes.append(RuntimeEntry(str(r["name"]), str(r["path"]), str(r.get("engine", DEFAULT_ENGINE))))
    return s


def parse_profiles(doc, where="profiles.toml", problems: list[str] | None = None) -> list[ModelEntry]:
    problems = [] if problems is None else problems
    data = doc.unwrap() if hasattr(doc, "unwrap") else dict(doc)
    for key in sorted(set(data) - {"models", "schema"}):
        problems.append(f"{where}: unknown key '{key}', ignored")
    out: list[ModelEntry] = []
    seen: set[str] = set()
    for i, m in enumerate(data.get("models", [])):
        w = f"{where} models[{i}]"
        if not m.get("file") or not isinstance(m.get("file"), str):
            problems.append(f"{w}: 'file' is required; skipped")
            continue
        entry, bad = _fill(ModelEntry, m, w, problems)
        if norm(entry.file) in seen:
            problems.append(f"{w}: {entry.file} is listed twice; skipped")
            continue
        seen.add(norm(entry.file))
        if bad:
            _mark_invalid(entry, bad, "model", problems)
        for j, p in enumerate(m.get("profiles", [])):
            pw = f"{w}.profiles[{j}]"
            prof, bad = _fill(Profile, p, pw, problems)
            if "engine" not in p:
                prof.engine = DEFAULT_ENGINE
            if prof.engine not in ENGINE_IDS:
                bad["engine"] = f"{pw}: engine '{prof.engine}' is not one of {', '.join(ENGINE_IDS)}"
            if "name" in bad or not prof.name or entry.profile(prof.name):
                problems.append(f"{pw}: profile name invalid or used twice; skipped")
                continue
            if "/" in prof.name:
                problems.append(f"{pw}: profile name '{prof.name}' cannot contain '/'; skipped")
                continue
            for i, item in enumerate(prof.env):
                if not isinstance(item, str) or "=" not in item or not item.partition("=")[0]:
                    bad["env"] = f"{pw}: env[{i}] must be KEY=VALUE"
                    break
            for engine in ENGINE_IDS:
                if engine not in p:
                    continue
                ow = f"{pw}.{engine}"
                opts, obad = _fill(PROFILE_OPTIONS[engine], p[engine], ow, problems)
                obad.update(_check_options(engine, opts, ow, allow_empty=True))
                if obad:
                    _mark_invalid(opts, obad, "profile", problems)
                setattr(prof, engine, opts)
            if bad:
                _mark_invalid(prof, bad, "profile", problems)
            entry.profiles.append(prof)
        out.append(entry)
    return out


def _toml_value(value):
    """Paths as literal strings, so hand edits need no backslash escaping."""
    if isinstance(value, str) and "\\" in value and "'" not in value and "\n" not in value:
        return tomlkit.string(value, literal=True)
    if isinstance(value, list):
        arr = tomlkit.array()
        arr.extend(_toml_value(v) for v in value)
        return arr
    return value


def _first_by(tables, key) -> tuple[dict, list]:
    """Tables by key(table), first one wins; the rest (no key, or repeated) were skipped on load
    and are written back as they are, so a save never drops what the app couldn't read."""
    first: dict = {}
    rest: list = []
    for t in tables:
        k = key(t) if isinstance(t, dict) else None
        if k and k not in first:
            first[k] = t
        else:
            rest.append(t)
    return first, rest


def _sync(table, obj, keep_defaults=()):
    """Write non-default dataclass fields into a tomlkit table; drop keys that went back to default.
    A value marked invalid on load is left as it is in the file until it's edited in the app."""
    invalid = getattr(obj, "invalid", {})
    for f in _scalars(type(obj)).values():
        if f.name in invalid:
            continue
        value = getattr(obj, f.name)
        if value == _default(f) and f.name not in keep_defaults:
            if f.name in table:
                del table[f.name]
        elif f.name not in table or table[f.name] != value:
            table[f.name] = _toml_value(value)


def _sync_engine_block(pt, prof: Profile, engine: str) -> None:
    """Sync one [models.profiles.<engine>] table; keep it only when it has anything in it."""
    opts = getattr(prof, engine)
    existing = pt.get(engine)
    table = existing if isinstance(existing, dict) else tomlkit.table()
    _sync(table, opts)
    if len(table):
        if existing is None:
            pt[engine] = table
    elif existing is not None:
        del pt[engine]


class Config:
    def __init__(self, settings_path: Path, profiles_path: Path):
        self.settings_path = Path(settings_path)
        self.profiles_path = Path(profiles_path)
        self._sdoc = None
        self._pdoc = None
        self.settings = Settings()
        self.models: list[ModelEntry] = []
        self.problems: list[str] = []
        self._mtimes: tuple = (None, None)

    # ---- loading ----
    def _mtime(self, p: Path):
        try:
            return p.stat().st_mtime_ns
        except OSError:
            return None

    def load(self) -> None:
        """Load both files (creating defaults). A file that isn't valid TOML raises and the previous
        config is kept; bad keys and entries are skipped and listed in self.problems."""
        from llama_launcher import migrate

        if not self.settings_path.exists():
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            self.settings_path.write_text(_DEFAULT_SETTINGS_TEXT, encoding="utf-8")
        if not self.profiles_path.exists():
            self.profiles_path.parent.mkdir(parents=True, exist_ok=True)
            self.profiles_path.write_text(_DEFAULT_PROFILES_TEXT, encoding="utf-8")
        try:
            migrate.migrate_files(self.settings_path, self.profiles_path, write=True)
        except migrate.MigrationError as e:
            raise ConfigError(str(e)) from e
        try:
            sdoc = tomlkit.parse(read_text(self.settings_path))
        except Exception as e:
            raise ConfigError(f"{self.settings_path.name}: {e}") from e
        try:
            pdoc = tomlkit.parse(read_text(self.profiles_path))
        except Exception as e:
            raise ConfigError(f"{self.profiles_path.name}: {e}") from e
        problems: list[str] = []
        settings = parse_settings(sdoc, self.settings_path.name, problems)
        models = parse_profiles(pdoc, self.profiles_path.name, problems)
        self._sdoc, self._pdoc, self.settings, self.models = sdoc, pdoc, settings, models
        self.problems = problems
        self._mtimes = (self._mtime(self.settings_path), self._mtime(self.profiles_path))

    def changed_on_disk(self) -> bool:
        return (self._mtime(self.settings_path), self._mtime(self.profiles_path)) != self._mtimes

    # ---- saving ----
    def save_settings(self) -> None:
        s, doc = self.settings, self._sdoc
        _sync(doc, s, keep_defaults=tuple(_scalars(Settings)))
        if "global" not in doc or not isinstance(doc["global"], dict):
            doc["global"] = tomlkit.table()
        for engine in ENGINE_IDS:
            gtab = doc["global"]
            if engine not in gtab or not isinstance(gtab[engine], dict):
                gtab[engine] = tomlkit.table()
            _sync(gtab[engine], getattr(s, f"global_{engine}"), keep_defaults=("idle_mode", "idle_seconds", "args"))
        if s.default_runtimes:
            if "default_runtimes" not in doc or not isinstance(doc["default_runtimes"], dict):
                doc["default_runtimes"] = tomlkit.table()
            dr = doc["default_runtimes"]
            for engine in list(dr):
                if engine not in s.default_runtimes:
                    del dr[engine]
            for engine, name in s.default_runtimes.items():
                dr[engine] = name
        elif "default_runtimes" in doc:
            del doc["default_runtimes"]
        existing, skipped = _first_by(doc.get("runtimes", []), lambda t: t["name"] if _runtime_ok(t) else None)
        aot = AoT([])
        for r in s.runtimes:
            t = existing.get(r.name) or tomlkit.table()
            t["name"], t["engine"], t["path"] = r.name, r.engine, _toml_value(r.path)
            aot.append(t)
        for t in skipped:
            aot.append(t)
        if "runtimes" in doc:
            del doc["runtimes"]
        if len(aot):
            doc["runtimes"] = aot
        self._write(self.settings_path, doc)

    def _sync_profile(self, pt, prof: Profile) -> None:
        _sync(pt, prof, keep_defaults=("name", "engine"))
        for engine in ENGINE_IDS:
            _sync_engine_block(pt, prof, engine)

    def save_profiles(self) -> None:
        doc = self._pdoc
        if "schema" in doc:
            doc["schema"] = SCHEMA_VERSION
        current = doc.get("models") or []
        same_shape = len(current) == len(self.models) and all(
            norm(t.get("file") or "") == norm(m.file)
            and [p.get("name", DEFAULT_PROFILE) for p in t.get("profiles", [])] == [p.name for p in m.profiles]
            for t, m in zip(current, self.models, strict=True)
        )
        if same_shape:
            for t, m in zip(current, self.models, strict=True):
                _sync(t, m, keep_defaults=("file",))
                for pt, p in zip(t.get("profiles", []), m.profiles, strict=True):
                    self._sync_profile(pt, p)
            self._write(self.profiles_path, doc)
            return
        old_models, skipped = _first_by(
            doc.get("models", []), lambda t: norm(t["file"]) if isinstance(t.get("file"), str) and t["file"] else None
        )
        aot = AoT([])
        for m in self.models:
            t = old_models.get(norm(m.file))
            if t is None:
                t = tomlkit.table()
            _sync(t, m, keep_defaults=("file",))
            old_profiles, skipped_profiles = _first_by(t.get("profiles", []), lambda p: p.get("name", DEFAULT_PROFILE))
            paot = AoT([])
            for p in m.profiles:
                pt = old_profiles.get(p.name) or tomlkit.table()
                self._sync_profile(pt, p)
                paot.append(pt)
            for pt in skipped_profiles:
                paot.append(pt)
            if "profiles" in t:
                del t["profiles"]
            if len(paot):
                t["profiles"] = paot
            aot.append(t)
        for t in skipped:
            aot.append(t)
        if "models" in doc:
            del doc["models"]
        if len(aot):
            doc["models"] = aot
        self._write(self.profiles_path, doc)

    def _write(self, path: Path, doc) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(re.sub(r"\n{3,}", "\n\n", tomlkit.dumps(doc)), encoding="utf-8")
            replace_file(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
        self._mtimes = (self._mtime(self.settings_path), self._mtime(self.profiles_path))

    # ---- lookups ----
    def model(self, file: str) -> ModelEntry | None:
        key = norm(file)
        return next((m for m in self.models if norm(m.file) == key), None)
