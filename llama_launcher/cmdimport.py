"""Import profiles from engine command lines (llama-server, basalt, rustingstrata).

    python -m llama_launcher.cmdimport FILE [--write] [--replace] [--show-commands]

FILE (or - for stdin) is JSON: a list of {"name": "...", "command": [...]} where "command" is a full
engine command line (exe first), as a list or a single string. Entries may carry "engine" (inferred
from the executable name when absent) and "env" (a {name: value} object). Nothing is written without
--write. A profile that already exists with different settings is a conflict and is skipped unless
--replace is given; runtimes and model folders are matched by path and engine, so re-running adds
nothing twice.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from llama_launcher import launch, paths
from llama_launcher.args import ArgError, Flag, format_argv, join_flags, parse, tokenize
from llama_launcher.config import (
    PROFILE_OPTIONS,
    Config,
    ConfigError,
    IdleMode,
    LlamaOptions,
    ModelEntry,
    Profile,
    RuntimeEntry,
    Settings,
)
from llama_launcher.engines import ENGINES, get_engine
from llama_launcher.engines.base import Engine
from llama_launcher.paths import norm
from llama_launcher.runtimes import HelpTable, Runtime, RuntimeProbe
from llama_launcher.server_flags import (
    ALIAS,
    CACHE_FLAGS,
    CONNECTION,
    CTX_SIZE,
    DRAFT_MODEL,
    FIELDS,
    LORA,
    MANAGED,
    MMPROJ,
    MODEL,
    SLEEP_IDLE_SECONDS,
)

_IGNORED_IN_COMPARE = (*CONNECTION, SLEEP_IDLE_SECONDS)


class CommandImportError(ValueError):
    pass


class Outcome(StrEnum):
    NEW = "new"
    UNCHANGED = "unchanged"
    CONFLICT = "conflict"
    REPLACED = "replaced"
    ERROR = "error"


@dataclass
class Entry:
    name: str
    argv: list[str]
    engine: str = ""
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class Result:
    name: str
    status: Outcome
    model: str = ""
    runtime: str = ""
    detail: str = ""
    exact: bool | None = None
    argv: list[str] = field(default_factory=list)
    profile: Profile | None = field(default=None, repr=False)
    model_entry: ModelEntry | None = field(default=None, repr=False)
    help_table: HelpTable | None = field(default=None, repr=False)
    flags: list[Flag] = field(default_factory=list, repr=False)


@dataclass
class Plan:
    settings: Settings
    models: list[ModelEntry]
    results: list[Result]
    setting_changes: list[str]
    notes: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.setting_changes) or any(r.status in (Outcome.NEW, Outcome.REPLACED) for r in self.results)


def load_entries(text: str) -> list[Entry]:
    try:
        data = json.loads(text.removeprefix("﻿"))  # PowerShell pipes add a BOM
    except ValueError as e:
        raise CommandImportError(f"not valid JSON: {e}") from None
    if not isinstance(data, list):
        raise CommandImportError('expected a JSON list of {"name", "command"} objects')
    out = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or not item.get("name") or not item.get("command"):
            raise CommandImportError(f'entry {i}: needs "name" and "command"')
        cmd = item["command"]
        argv = tokenize(cmd) if isinstance(cmd, str) else [str(a) for a in cmd]
        engine = item.get("engine", "")
        if not isinstance(engine, str):
            raise CommandImportError(f"entry {i}: 'engine' must be a string")
        env = item.get("env") or {}
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise CommandImportError(f'entry {i}: "env" must be an object of string values')
        out.append(Entry(str(item["name"]), argv, engine.strip(), dict(env)))
    return out


def _engine_for(entry: Entry) -> Engine:
    if entry.engine:
        if entry.engine not in ENGINES:
            raise ValueError(f"unknown engine '{entry.engine}' (expected {', '.join(ENGINES)})")
        return get_engine(entry.engine)
    base = os.path.basename(entry.argv[0]).lower() if entry.argv else ""
    for engine in ENGINES.values():
        for name in engine.exe_names:
            stem_name = name.lower()[:-4] if name.lower().endswith(".exe") else name.lower()
            if base == name.lower() or base.startswith(stem_name):
                return engine
    return get_engine("llamacpp")


def _runtime_name(folder: str, taken: set[str]) -> str:
    base = os.path.basename(os.path.normpath(folder))
    if base.lower() == "bin":  # build\bin -> the build folder's name
        base = os.path.basename(os.path.dirname(os.path.normpath(folder)))
    base = base or "llama"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def _under(path: str, folder: str) -> bool:
    p, f = norm(path), norm(folder).rstrip("\\/")
    return p == f or p.startswith(f + os.sep)


def _canon(flags: list[Flag], help_table: HelpTable) -> dict[str, str | None]:
    return {help_table.canonical(f.flag): f.value for f in flags}


def _extract_model_flags(engine: Engine, argv: list[str], help_table: HelpTable) -> tuple[str | None, list[Flag]]:
    """Model path and flags from a full engine command line (exe first)."""
    if len(argv) < 2:
        return None, []
    if engine.id == "basalt":
        if argv[1] != "serve":
            raise ArgError("basalt command must start with 'serve'")
        if len(argv) < 3:
            return None, []
        if not argv[2].startswith("-"):
            flags = parse(argv[3:], help_table)
            return argv[2], flags
        flags = parse(argv[2:], help_table)
        return _canon(flags, help_table).get("--model"), flags
    if engine.id == "rustingstrata":
        if argv[1] != "serve":
            raise ArgError("rustingstrata command must start with 'serve'")
        flags = parse(argv[2:], help_table)
        return _canon(flags, help_table).get(MODEL), flags
    flags = parse(argv[1:], help_table)
    return _canon(flags, help_table).get(MODEL), flags


@dataclass
class _Parsed:
    """One command whose flags parsed and that names a model."""

    index: int  # position in the input; results are reported in this order
    entry: Entry
    engine: Engine
    help_table: HelpTable
    flags: list[Flag]
    model: str
    values: dict[str, str | None] = field(init=False)

    def __post_init__(self):
        self.values = _canon(self.flags, self.help_table)

    def canonical(self, flag: str) -> str:
        return self.help_table.canonical(flag)

    def get(self, flag: str) -> str | None:
        return self.values.get(self.canonical(flag))


def _managed_flags(engine: Engine) -> set[str]:
    if engine.id == "llamacpp":
        return set(MANAGED)
    flags = set(engine.reserved) | set(engine.connection_flags) | {ALIAS}
    if engine.idle_flag:
        flags.add(engine.idle_flag)
    for option in engine.options:
        flags.update(option.flags)
    return flags


def plan(
    entries: list[Entry],
    settings: Settings,
    models: list[ModelEntry],
    help_for: Callable[[str], HelpTable],
    replace: bool = False,
) -> Plan:
    s = copy.deepcopy(settings)
    out = copy.deepcopy(models)
    parsed, results = _parse_entries(entries, help_for)
    changes = _promote_shared(parsed, s)
    runtimes, runtime_changes = _assign_runtimes(parsed, s)
    changes += runtime_changes
    ignored: dict[str, int] = {}
    for p, rt in zip(parsed, runtimes, strict=True):
        if change := _add_model_folder(s, p.model):
            changes.append(change)
        connection = {p.canonical(x) for x in p.engine.connection_flags}
        for f in p.flags:
            if p.canonical(f.flag) in connection:
                ignored[f.flag] = ignored.get(f.flag, 0) + 1
        results.append((p.index, _import_profile(p, s, out, rt, replace)))
    results.sort(key=lambda pair: pair[0])
    notes = [f"ignored {', '.join(ignored)} in the commands: llama-launcher sets these itself"] if ignored else []
    return Plan(s, out, [r for _, r in results], changes, notes)


def _parse_entries(
    entries: list[Entry], help_for: Callable[[str], HelpTable]
) -> tuple[list[_Parsed], list[tuple[int, Result]]]:
    """The usable commands, and an error result (with its input position) for each one that isn't."""
    parsed: list[_Parsed] = []
    errors: list[tuple[int, Result]] = []
    seen: set[tuple[str, str]] = set()
    for i, e in enumerate(entries):
        try:
            engine = _engine_for(e)
            help_table = help_for(e.argv[0]) if engine.id == "llamacpp" and e.argv else HelpTable()
            model, flags = _extract_model_flags(engine, e.argv, help_table)
        except (ArgError, ValueError) as err:
            errors.append((i, Result(e.name, Outcome.ERROR, detail=str(err))))
            continue
        if not model:
            msg = (
                "no -m/--model in the command"
                if engine.id == "llamacpp"
                else f"no model in the {engine.server_label} command"
            )
            errors.append((i, Result(e.name, Outcome.ERROR, detail=msg)))
            continue
        if (norm(model), e.name) in seen:
            errors.append(
                (i, Result(e.name, Outcome.ERROR, model=model, detail="the input has this model + name twice"))
            )
            continue
        seen.add((norm(model), e.name))
        parsed.append(_Parsed(i, e, engine, help_table, flags, model))
    return parsed, errors


def _promote_shared(parsed: list[_Parsed], s: Settings) -> list[str]:
    """With several commands for one engine, values they all share move to that engine's global args
    (and for llama.cpp the global cache fields) when it doesn't set them yet."""
    changes: list[str] = []
    groups: dict[str, list[_Parsed]] = defaultdict(list)
    for p in parsed:
        groups[p.engine.id].append(p)
    for engine_id, group in groups.items():
        engine = group[0].engine
        g = s.global_for(engine_id)
        if g.args and (engine.profile_only_flags or engine.profile_only_prefixes):
            try:
                current = parse(tokenize(g.args), group[0].help_table)
            except ArgError:
                current = []
            keep = [f for f in current if not engine.is_profile_only(group[0].canonical(f.flag))]
            if len(keep) != len(current):
                removed = [f.flag for f in current if engine.is_profile_only(group[0].canonical(f.flag))]
                g.args = join_flags(keep)
                changes.append(f"removed profile-only flags from global {engine_id} args: {' '.join(removed)}")
        if len(group) < 2:
            continue
        if not g.args:
            first = group[0]
            managed = {first.canonical(x) for x in _managed_flags(first.engine)}
            candidates = {
                first.canonical(f.flag): f
                for f in first.flags
                if first.canonical(f.flag) not in managed and not first.engine.is_profile_only(first.canonical(f.flag))
            }
            missing = object()
            common = [
                f for key, f in candidates.items() if all(p.values.get(key, missing) == f.value for p in group[1:])
            ]
            if common:
                g.args = join_flags(common)
                changes.append(
                    f"global args = {g.args}" if engine_id == "llamacpp" else f"global {engine_id} args = {g.args}"
                )
        if engine_id != "llamacpp":
            continue
        for attr, flag in CACHE_FLAGS.items():
            values = {p.get(flag) for p in group}
            if len(values) == 1 and None not in values and not getattr(g, attr):
                setattr(g, attr, values.pop())
                changes.append(f"global {attr} = {getattr(g, attr)}")
    return changes


def _assign_runtimes(parsed: list[_Parsed], s: Settings) -> tuple[list[RuntimeEntry], list[str]]:
    """Each command's runtime, matched by engine and exe folder or added; the most used one per
    engine becomes that engine's default."""
    runtimes: list[RuntimeEntry] = []
    changes: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for p in parsed:
        engine_id = p.engine.id
        folder = os.path.dirname(p.entry.argv[0])
        rt = next((r for r in s.runtimes if norm(r.path) == norm(folder) and r.engine == engine_id), None)
        if rt is None:
            rt = RuntimeEntry(_runtime_name(folder, {r.name for r in s.runtimes}), folder, engine_id)
            s.runtimes.append(rt)
            changes.append(f"+ runtime {rt.name} = {folder}" + (f" ({engine_id})" if engine_id != "llamacpp" else ""))
        runtimes.append(rt)
        counts[(engine_id, rt.name)] = counts.get((engine_id, rt.name), 0) + 1
    for engine_id in dict.fromkeys(p.engine.id for p in parsed):
        if s.default_runtimes.get(engine_id):
            continue
        candidates = {name: n for (eid, name), n in counts.items() if eid == engine_id}
        if candidates:
            chosen = max(candidates, key=candidates.get)
            s.default_runtimes[engine_id] = chosen
            changes.append(
                f"default runtime = {chosen}" if engine_id == "llamacpp" else f"default {engine_id} runtime = {chosen}"
            )
    return runtimes, changes


def _add_model_folder(s: Settings, model_path: str) -> str | None:
    folder = os.path.dirname(model_path)
    if any(_under(folder, f) for f in s.model_folders):
        return None
    s.model_folders.append(folder)
    return f"+ model folder {folder}"


def _env_list(env: dict[str, str]) -> list[str]:
    return [f"{key}={value}" for key, value in env.items()]


def _import_profile(p: _Parsed, s: Settings, out: list[ModelEntry], rt: RuntimeEntry, replace: bool) -> Result:
    """This command as a profile, added to `out` unless a different profile already has its name."""
    model_path = p.model
    model = next((m for m in out if norm(m.file) == norm(model_path)), None)
    new_model = model is None
    if new_model:
        model = ModelEntry(model_path)
    prof = _build_profile(p, s, rt)

    old = model.profile(p.entry.name)
    res = Result(p.entry.name, Outcome.NEW, model=model_path, runtime=rt.name, argv=p.entry.argv)
    if old is not None:
        if old == prof:
            res.status = Outcome.UNCHANGED
        elif replace:
            res.status = Outcome.REPLACED
        else:
            res.status = Outcome.CONFLICT
            res.detail = "; ".join(
                filter(None, [res.detail, "a different profile with this name exists (use --replace)"])
            )
    if res.status in (Outcome.NEW, Outcome.REPLACED):
        if new_model:
            out.append(model)
        if old is not None:
            model.profiles[model.profiles.index(old)] = prof
        else:
            model.profiles.append(prof)
    res.profile, res.model_entry, res.help_table, res.flags = prof, model, p.help_table, p.flags
    _check_exact(res, s)
    return res


def _build_profile(p: _Parsed, s: Settings, rt: RuntimeEntry) -> Profile:
    if p.engine.id == "llamacpp":
        return _build_llama_profile(p, s, rt)
    return _build_engine_profile(p, s, rt)


def _build_llama_profile(p: _Parsed, s: Settings, rt: RuntimeEntry) -> Profile:
    """Fields for the flags that have one; the rest are profile args, minus what global args already set."""
    g = s.global_llamacpp
    try:
        global_flags = _canon(parse(tokenize(g.args), p.help_table), p.help_table)
    except ArgError:
        global_flags = {}
    covered = {k for k, v in global_flags.items() if k in p.values and p.values[k] == v}
    skip = {p.canonical(x) for x in (*FIELDS, *CONNECTION)} | covered
    if p.canonical(SLEEP_IDLE_SECONDS) in p.values:
        skip.add(p.canonical(SLEEP_IDLE_SECONDS))
    rest = [f for f in p.flags if p.canonical(f.flag) not in skip]
    alias = p.get(ALIAS) or ""
    ctx = p.get(CTX_SIZE)
    sleep = p.get(SLEEP_IDLE_SECONDS)
    idle_mode, idle_seconds = "", 0
    if sleep and sleep.lstrip("-").isdigit():
        if int(sleep) <= 0:
            idle_mode = IdleMode.OFF.value
        elif not (g.idle_mode == IdleMode.SLEEP and g.idle_seconds == int(sleep)):
            idle_mode, idle_seconds = IdleMode.SLEEP.value, int(sleep)
    opts = LlamaOptions(
        ctx_size=int(ctx) if ctx and ctx.isdigit() else 0,
        **{attr: "" if p.get(flag) in (None, getattr(g, attr)) else p.get(flag) for attr, flag in CACHE_FLAGS.items()},
        mmproj=p.get(MMPROJ) or "",
        draft="" if p.canonical(DRAFT_MODEL) in covered else (p.get(DRAFT_MODEL) or ""),
        lora="" if p.canonical(LORA) in covered else (p.get(LORA) or ""),
        idle_mode=idle_mode,
        idle_seconds=idle_seconds,
    )
    return Profile(
        name=p.entry.name,
        engine="llamacpp",
        alias="" if alias == launch.stem(p.model) else alias,
        args=join_flags(rest),
        unset=sorted(k for k in global_flags if k not in p.values),
        env=_env_list(p.entry.env),
        runtime="" if rt.name == s.default_runtimes.get("llamacpp") else rt.name,
        llamacpp=opts,
    )


def _build_engine_profile(p: _Parsed, s: Settings, rt: RuntimeEntry) -> Profile:
    """Basalt and rustingstrata: fill the engine's option fields, keep the rest as args."""
    engine, engine_id = p.engine, p.engine.id
    g = s.global_for(engine_id)
    try:
        global_flags = _canon(parse(tokenize(g.args), p.help_table), p.help_table)
    except ArgError:
        global_flags = {}
    global_flags = {k: v for k, v in global_flags.items() if not engine.is_profile_only(k)}
    opts = PROFILE_OPTIONS[engine_id]()
    skip: set[str] = set()
    for flag in (*engine.connection_flags, *engine.reserved, ALIAS):
        skip.add(p.canonical(flag))
    for option in engine.options:
        if option.semantic in ("idle_mode", "idle_seconds") or not option.flags:
            continue
        value = p.get(option.flags[0])
        if value is None:
            continue
        if option.kind == "int":
            if not value.lstrip("-").isdigit():
                continue
            setattr(opts, option.key, int(value))
        elif not (option.inherit and value == getattr(g, option.key, "")):
            setattr(opts, option.key, value)
        skip.add(p.canonical(option.flags[0]))
    if engine.idle_flag:
        idle_value = p.get(engine.idle_flag)
        if idle_value is not None:
            skip.add(p.canonical(engine.idle_flag))
            if idle_value.lstrip("-").isdigit():
                n = int(idle_value)
                if n <= 0:
                    opts.idle_mode, opts.idle_seconds = IdleMode.OFF.value, 0
                elif not (g.idle_mode == IdleMode.UNLOAD and g.idle_seconds == n):
                    opts.idle_mode, opts.idle_seconds = IdleMode.UNLOAD.value, n
    covered = {k for k, v in global_flags.items() if k in p.values and p.values[k] == v}
    skip |= covered
    rest = [f for f in p.flags if p.canonical(f.flag) not in skip]
    inherited_global = {
        p.canonical(opt.flags[0]) for opt in engine.global_options() if opt.flags and getattr(g, opt.key, "")
    }
    alias = p.get(ALIAS) or ""
    prof = Profile(
        name=p.entry.name,
        engine=engine_id,
        alias="" if alias == launch.stem(p.model) else alias,
        args=join_flags(rest),
        unset=sorted(k for k in (set(global_flags) | inherited_global) if k not in p.values),
        env=_env_list(p.entry.env),
        runtime="" if rt.name == s.default_runtimes.get(engine_id) else rt.name,
    )
    setattr(prof, engine_id, opts)
    return prof


def _check_exact(r: Result, s: Settings) -> None:
    """Does the imported profile rebuild the same flags as the original command?"""
    assert r.profile is not None and r.model_entry is not None
    engine = get_engine(r.profile.engine)
    help_table = r.help_table or HelpTable()
    probe = copy.deepcopy(s)
    probe.global_for(engine.id).idle_mode = IdleMode.OFF.value
    spec = launch.build(
        probe,
        r.model_entry,
        r.profile,
        Runtime("x", "x", command_prefix=["x"], engine=engine.id),
        help_table,
    )
    try:
        if engine.id == "llamacpp":
            built_flags = parse(spec.argv[1:], help_table)
            built_model = r.model
            ignore = {help_table.canonical(x) for x in _IGNORED_IN_COMPARE}
        else:
            built_model, built_flags = _extract_model_flags(engine, spec.argv, help_table)
            ignore = {help_table.canonical(x) for x in (*engine.connection_flags, engine.idle_flag) if x}
            if built_model != r.model:
                r.exact = False
                return
    except ArgError:
        r.exact = False
        return
    built = {k: v for k, v in _canon(built_flags, help_table).items() if k not in ignore}
    source = {k: v for k, v in _canon(r.flags, help_table).items() if k not in ignore}
    alias_key = help_table.canonical(ALIAS)
    if engine.id == "llamacpp":
        model_key = help_table.canonical(MODEL)
        if model_key in source:
            source.setdefault(alias_key, launch.stem(str(source[model_key])))
    else:
        source.setdefault(alias_key, launch.stem(r.model))
    r.exact = built == source


def report(p: Plan, show_commands: bool = False) -> str:
    marks = {Outcome.NEW: "+", Outcome.UNCHANGED: "=", Outcome.CONFLICT: "!", Outcome.REPLACED: "~", Outcome.ERROR: "x"}
    lines = []
    for c in p.setting_changes:
        lines.append(f"  settings: {c}")
    for r in p.results:
        exact = (
            ""
            if r.exact is None
            else ("  (same flags as the command)" if r.exact else "  (FLAGS DIFFER from the command)")
        )
        line = f"{marks[r.status]} {r.status:<9} {r.name:<36} {os.path.basename(r.model)}"
        lines.append(line + (f"  [{r.runtime}]" if r.runtime else "") + exact)
        if r.detail:
            lines.append(f"      {r.detail}")
        if show_commands and r.argv:
            lines.append("      " + format_argv(r.argv))
    counts = {k: sum(r.status == k for r in p.results) for k in marks}
    lines.append(", ".join(f"{v} {k}" for k, v in counts.items() if v) or "nothing to import")
    lines += [f"note: {n}" for n in p.notes]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="JSON file, or - for stdin")
    ap.add_argument("--write", action="store_true", help="write settings.toml and profiles.toml")
    ap.add_argument("--replace", action="store_true", help="overwrite profiles that already exist with other settings")
    ap.add_argument("--show-commands", action="store_true", help="print each source command line")
    a = ap.parse_args(argv)

    if a.file == "-":
        sys.stdin.reconfigure(encoding="utf-8")
        text = sys.stdin.read()
    else:
        with open(a.file, encoding="utf-8") as f:
            text = f.read()
    try:
        entries = load_entries(text)
    except CommandImportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cfg = Config(paths.settings_file(), paths.profiles_file())
    try:
        cfg.load()
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for problem in cfg.problems:
        print(f"config: {problem}", file=sys.stderr)
    probe = RuntimeProbe()

    def help_for(exe: str) -> HelpTable:
        rt = Runtime("import", os.path.dirname(exe), engine="llamacpp")
        try:
            return probe.info(rt).help_table
        except RuntimeError as e:
            print(f"note: {e}; flags parsed without its flag list", file=sys.stderr)
            return HelpTable()

    p = plan(entries, cfg.settings, cfg.models, help_for, a.replace)
    print(report(p, a.show_commands))
    if not a.write:
        print("\ndry run: nothing written (add --write to apply)")
        return 0
    if not p.has_changes:
        print("\nnothing to write")
        return 0
    cfg.settings, cfg.models = p.settings, p.models
    cfg.save_settings()
    cfg.save_profiles()
    print(f"\nwrote {cfg.settings_path} and {cfg.profiles_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
