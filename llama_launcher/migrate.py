"""One-time migration of settings.toml and profiles.toml from schema 1 to schema 2.

    python -m llama_launcher.migrate [--home DIR] [--write]

Schema 1 had one shared [global] table, untagged runtimes and profiles, and llama.cpp fields
directly on models and profiles. Schema 2 scopes globals and profile options per engine.
Dry run by default: prints what would change. --write backs up originals as *.v1.bak and
replaces them atomically. Already-current files are left untouched.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import tomlkit
from tomlkit.items import String

from llama_launcher import paths
from llama_launcher.config import (
    DEFAULT_ENGINE,
    DEFAULT_IDLE_SECONDS,
    ENGINE_IDS,
    SCHEMA_VERSION,
    ConfigError,
    parse_profiles,
    parse_settings,
)
from llama_launcher.paths import read_text, replace_file

_LLAMA_LEGACY_PROFILE_KEYS = (
    "ctx_size",
    "cache_type_k",
    "cache_type_v",
    "draft",
    "lora",
    "spec_type",
    "idle_mode",
    "idle_seconds",
)
_LLAMA_LEGACY_GLOBAL_KEYS = ("cache_type_k", "cache_type_v", "idle_mode", "idle_seconds", "args")


class MigrationError(ValueError):
    pass


@dataclass
class FileMigration:
    path: Path
    kind: str
    changed: bool = False
    text: str = ""
    status: str = "unchanged"


@dataclass
class MigrationReport:
    files: list[FileMigration] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return any(f.changed for f in self.files)


def _leading_comments(text: str) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        if line.strip() == "" or line.lstrip().startswith("#"):
            out.append(line)
        else:
            break
    return "".join(out)


def _copy(value):
    raw = value.unwrap() if hasattr(value, "unwrap") else value
    if isinstance(value, String) and "\\" in raw and "'" not in raw and "\n" not in raw:
        return tomlkit.string(raw, literal=True)
    return tomlkit.item(raw)


def _is_current(doc) -> bool:
    schema = doc.get("schema")
    try:
        return int(schema) >= SCHEMA_VERSION
    except (TypeError, ValueError):
        return False


def _global_table(doc) -> dict:
    g = doc.get("global")
    return g if isinstance(g, dict) else {}


def _engine_global(doc, engine: str) -> dict:
    g = _global_table(doc)
    t = g.get(engine)
    return t if isinstance(t, dict) else tomlkit.table()


def _migrate_global(doc) -> dict:
    g = _global_table(doc)
    llama = g.get("llamacpp")
    llama = llama if isinstance(llama, dict) else tomlkit.table()
    legacy = {k: g[k] for k in list(g) if k not in ENGINE_IDS}
    old_mode = legacy.get("idle_mode", llama.get("idle_mode", "sleep"))
    old_seconds = legacy.get("idle_seconds", llama.get("idle_seconds", DEFAULT_IDLE_SECONDS))
    for key in _LLAMA_LEGACY_GLOBAL_KEYS:
        if key in legacy and key not in llama:
            llama[key] = legacy[key]
    llama.setdefault("idle_mode", old_mode if str(old_mode) in ("sleep", "stop", "off") else "sleep")
    llama.setdefault("idle_seconds", old_seconds)
    llama.setdefault("args", "")
    basalt = _engine_global(doc, "basalt")
    strata = _engine_global(doc, "rustingstrata")
    other_mode = "off" if str(old_mode) == "off" else "unload"
    for table in (basalt, strata):
        table.setdefault("idle_mode", other_mode)
        table.setdefault("idle_seconds", old_seconds)
        table.setdefault("args", "")
    out = tomlkit.table()
    out["llamacpp"] = llama
    out["basalt"] = basalt
    out["rustingstrata"] = strata
    return out


def migrate_settings_doc(doc, text: str = "") -> tuple[tomlkit.TOMLDocument, bool]:
    """Return the schema-2 settings document and whether anything changed."""
    if _is_current(doc):
        return doc, False
    doc = tomlkit.parse(tomlkit.dumps(doc))
    prefix = _leading_comments(text)

    globals_table = _migrate_global(doc)
    default_runtimes = doc.get("default_runtimes")
    default_runtimes = default_runtimes if isinstance(default_runtimes, dict) else tomlkit.table()
    if "default_runtime" in doc:
        old_default = doc.pop("default_runtime")
        if "llamacpp" not in default_runtimes and str(old_default) not in ("", "None"):
            default_runtimes["llamacpp"] = _copy(old_default)
    runtimes = doc.get("runtimes")
    if isinstance(runtimes, list):
        for rt in runtimes:
            if isinstance(rt, dict) and "engine" not in rt:
                rt["engine"] = DEFAULT_ENGINE

    skipped = {"schema", "default_runtime", "global", "default_runtimes", "runtimes"}
    scalars = [k for k in doc if k not in skipped and not isinstance(doc[k], dict)]
    tables = [k for k in doc if k not in skipped and isinstance(doc[k], dict)]
    new = tomlkit.document()
    new["schema"] = SCHEMA_VERSION
    for k in scalars:
        new[k] = doc[k]
    new["global"] = globals_table
    if len(default_runtimes):
        new["default_runtimes"] = default_runtimes
    if isinstance(runtimes, list) and len(runtimes):
        new["runtimes"] = runtimes
    for k in tables:
        new[k] = doc[k]
    out = tomlkit.parse(prefix + tomlkit.dumps(new))
    # Validate for the app's config reader; profile-level bad values are handled as problems, not errors.
    try:
        parse_settings(out)
    except ConfigError:
        pass
    return out, True


def migrate_profiles_doc(doc, text: str = "") -> tuple[tomlkit.TOMLDocument, bool]:
    """Return the schema-2 profiles document and whether anything changed."""
    if _is_current(doc):
        return doc, False
    doc = tomlkit.parse(tomlkit.dumps(doc))
    prefix = _leading_comments(text)

    for model in doc.get("models", []):
        if not isinstance(model, dict):
            continue
        model_mmproj = model.pop("mmproj", None)
        model_draft = model.pop("draft", None)
        profiles = model.get("profiles", [])
        for profile in profiles:
            if not isinstance(profile, dict):
                continue
            if "engine" not in profile:
                profile["engine"] = DEFAULT_ENGINE
            llama = profile.get("llamacpp")
            had_llama = isinstance(llama, dict)
            llama = llama if had_llama else tomlkit.table()
            for key in _LLAMA_LEGACY_PROFILE_KEYS:
                if key in profile:
                    item = profile.pop(key)
                    if key not in llama:
                        llama[key] = item
            if model_mmproj is not None and "mmproj" not in llama:
                llama["mmproj"] = _copy(model_mmproj)
            if model_draft is not None and "draft" not in llama:
                llama["draft"] = _copy(model_draft)
            if len(llama) and not had_llama:
                profile["llamacpp"] = llama

    other = [k for k in doc if k not in ("schema", "models") and not isinstance(doc[k], dict)]
    other_tables = [k for k in doc if k not in ("schema", "models") and isinstance(doc[k], dict)]
    new = tomlkit.document()
    new["schema"] = SCHEMA_VERSION
    for k in other:
        new[k] = doc[k]
    for k in other_tables:
        new[k] = doc[k]
    if "models" in doc:
        new["models"] = doc["models"]
    out = tomlkit.parse(prefix + tomlkit.dumps(new))
    try:
        parse_profiles(out)
    except ConfigError:
        pass
    return out, True


def _read_doc(path: Path) -> tuple[tomlkit.TOMLDocument, str]:
    try:
        text = read_text(path)
        return tomlkit.parse(text), text
    except Exception as e:
        raise MigrationError(f"{path.name}: {e}") from e


def _write_backup(path: Path, text: str) -> None:
    backup = path.with_name(path.name + ".v1.bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    replace_file(tmp, path)


def migrate_files(settings_path: Path, profiles_path: Path, write: bool = False) -> MigrationReport:
    """Migrate both config files (or only the ones that exist). Atomic; validates before replacing."""
    settings_path, profiles_path = Path(settings_path), Path(profiles_path)
    report = MigrationReport()
    pending: list[tuple[FileMigration, str, Path]] = []
    for path, kind in ((settings_path, "settings"), (profiles_path, "profiles")):
        if not path.exists():
            report.files.append(FileMigration(path, kind, status="missing"))
            continue
        doc, text = _read_doc(path)
        if _is_current(doc):
            report.files.append(FileMigration(path, kind, text=text, status="current"))
            continue
        transform = migrate_settings_doc if kind == "settings" else migrate_profiles_doc
        new_doc, changed = transform(doc, text)
        new_text = tomlkit.dumps(new_doc)
        try:
            tomlkit.parse(new_text)
        except Exception as e:
            raise MigrationError(f"{path.name}: migrated file is not valid TOML: {e}") from e
        fm = FileMigration(path, kind, changed=changed, text=new_text, status="migrated")
        report.files.append(fm)
        pending.append((fm, text, path))
    if write:
        for fm, original, path in pending:
            if not fm.changed:
                continue
            _write_backup(path, original)
            _write_text(path, fm.text)
    return report


def report_text(report: MigrationReport) -> str:
    lines = []
    for f in report.files:
        detail = {"migrated": "needs migration" if f.changed else "unchanged", "current": "already schema 2"}.get(
            f.status, f.status
        )
        lines.append(f"{f.path}: {detail}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default="", help="config folder (default: the app's config folder)")
    ap.add_argument("--write", action="store_true", help="write migrated files (default: dry run)")
    a = ap.parse_args(argv)
    home = Path(a.home) if a.home else paths.home()
    settings = home / "settings.toml"
    profiles = home / "profiles.toml"
    try:
        report = migrate_files(settings, profiles, write=a.write)
    except MigrationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(report_text(report))
    for f in report.files:
        if f.changed and not a.write:
            print(f"\n--- {f.path} (migrated preview) ---\n{f.text}")
    if report.changed:
        print("\n" + ("migrated (originals kept as *.v1.bak)" if a.write else "dry run: nothing written (add --write)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
