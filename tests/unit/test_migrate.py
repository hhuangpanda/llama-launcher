"""Schema 1 -> schema 2 migration: idempotent, reproducible, preserves every runtime and profile."""

import tomlkit

from llama_launcher import migrate
from llama_launcher.config import Config, LlamaOptions

OLD_SETTINGS = r"""# my settings header
port = 9932
listen = "127.0.0.1"
api_key = ""
launch_at_startup = false
default_runtime = "llama"
model_folders = ['C:\models']

[global]
idle_mode = "sleep"    # keep me
idle_seconds = 1800
cache_type_k = "q8_0"
cache_type_v = "q4_0"
args = "--flash-attn on"

[[runtimes]]
name = "llama"
path = 'C:\llama'

[[runtimes]]
name = "build-cuda"
path = 'C:\src\llama.cpp\build-cuda\bin'
"""

OLD_PROFILES = r"""# my profiles header

[[models]]
file = 'C:\models\qwen.gguf'
mmproj = 'C:\models\mmproj.gguf'

[[models.profiles]]
name = "fast"
runtime = "llama"
ctx_size = 131072
cache_type_k = "q8_0"
idle_mode = "stop"
idle_seconds = 600
draft = 'C:\models\mtp.gguf'
lora = 'C:\models\lora.gguf'
spec_type = "draft-mtp"
args = "--temp 1"
unset = ["--parallel"]

[[models.profiles]]
name = "plain"
runtime = "build-cuda"

[[models]]
file = 'C:\models\other.gguf'
draft = 'C:\models\legacy-draft.gguf'
[[models.profiles]]
name = "p"
"""


def write_old(tmp_path, settings=OLD_SETTINGS, profiles=OLD_PROFILES):
    sp, pp = tmp_path / "settings.toml", tmp_path / "profiles.toml"
    sp.write_text(settings, encoding="utf-8")
    pp.write_text(profiles, encoding="utf-8")
    return sp, pp


def test_settings_migration_scopes_globals_and_keeps_all_runtimes(tmp_path):
    sp, pp = write_old(tmp_path)
    report = migrate.migrate_files(sp, pp)
    assert report.changed and all(f.status == "migrated" for f in report.files)
    # dry-run: nothing written yet
    assert sp.read_text() == OLD_SETTINGS and pp.read_text() == OLD_PROFILES
    migrate.migrate_files(sp, pp, write=True)
    doc = tomlkit.parse(sp.read_text())
    assert doc["schema"] == 2 and doc["port"] == 9932
    assert doc["default_runtimes"] == {"llamacpp": "llama"}
    assert [(r["name"], r["path"], r["engine"]) for r in doc["runtimes"]] == [
        ("llama", r"C:\llama", "llamacpp"),
        ("build-cuda", r"C:\src\llama.cpp\build-cuda\bin", "llamacpp"),
    ]
    llama, basalt, strata = doc["global"]["llamacpp"], doc["global"]["basalt"], doc["global"]["rustingstrata"]
    assert llama["idle_mode"] == "sleep" and llama["idle_seconds"] == 1800
    assert llama["cache_type_k"] == "q8_0" and llama["cache_type_v"] == "q4_0"
    assert llama["args"] == "--flash-attn on"
    # idle is duplicated per engine: same time, unload mode for the other engines
    assert basalt["idle_mode"] == "unload" and basalt["idle_seconds"] == 1800 and basalt["args"] == ""
    assert strata["idle_mode"] == "unload" and strata["idle_seconds"] == 1800 and strata["args"] == ""
    assert "idle_mode" not in doc["global"]  # no shared global keys left
    assert "# my settings header" in sp.read_text() and "# keep me" in sp.read_text()
    assert (tmp_path / "settings.toml.v1.bak").read_text(encoding="utf-8") == OLD_SETTINGS


def test_off_idle_copies_as_off(tmp_path):
    sp, pp = write_old(
        tmp_path,
        settings=OLD_SETTINGS.replace('idle_mode = "sleep"', 'idle_mode = "off"').replace(
            "idle_seconds = 1800", "idle_seconds = 60"
        ),
    )
    migrate.migrate_files(sp, pp, write=True)
    doc = tomlkit.parse(sp.read_text())
    for engine in ("llamacpp", "basalt", "rustingstrata"):
        assert doc["global"][engine]["idle_mode"] == "off" and doc["global"][engine]["idle_seconds"] == 60


def test_profiles_migration_moves_llama_fields_into_engine_blocks(tmp_path):
    sp, pp = write_old(tmp_path)
    migrate.migrate_files(sp, pp, write=True)
    doc = tomlkit.parse(pp.read_text())
    assert doc["schema"] == 2
    models = doc["models"]
    assert "mmproj" not in models[0] and "draft" not in models[1]
    fast, plain = models[0]["profiles"]
    assert fast["engine"] == "llamacpp" and fast["args"] == "--temp 1" and fast["unset"] == ["--parallel"]
    for key in ("ctx_size", "cache_type_k", "idle_mode", "idle_seconds", "draft", "lora", "spec_type"):
        assert key not in fast, key
    llama = fast["llamacpp"]
    assert llama["ctx_size"] == 131072 and llama["cache_type_k"] == "q8_0"
    assert llama["idle_mode"] == "stop" and llama["idle_seconds"] == 600
    assert llama["draft"] == r"C:\models\mtp.gguf" and llama["lora"] == r"C:\models\lora.gguf"
    assert llama["spec_type"] == "draft-mtp" and llama["mmproj"] == r"C:\models\mmproj.gguf"
    assert plain["engine"] == "llamacpp" and plain["llamacpp"]["mmproj"] == r"C:\models\mmproj.gguf"
    p = models[1]["profiles"][0]
    assert p["llamacpp"]["draft"] == r"C:\models\legacy-draft.gguf"
    assert "# my profiles header" in pp.read_text()
    assert (tmp_path / "profiles.toml.v1.bak").read_text(encoding="utf-8") == OLD_PROFILES
    # the migrated files load cleanly and keep all profiles and options
    cfg = Config(sp, pp)
    cfg.load()
    assert not cfg.problems
    assert [r.name for r in cfg.settings.runtimes] == ["llama", "build-cuda"]
    m = cfg.models[0]
    assert m.profiles[0].engine == "llamacpp" and isinstance(m.profiles[0].options, LlamaOptions)
    assert m.profiles[0].options.ctx_size == 131072 and m.profiles[0].options.mmproj.endswith("mmproj.gguf")
    assert m.profiles[1].options.draft == ""
    assert cfg.models[1].profiles[0].options.draft == r"C:\models\legacy-draft.gguf"


def test_migration_is_idempotent_and_skips_current(tmp_path):
    sp, pp = write_old(tmp_path)
    migrate.migrate_files(sp, pp, write=True)
    after = (sp.read_text(), pp.read_text())
    again = migrate.migrate_files(sp, pp, write=True)
    assert not again.changed and all(f.status == "current" for f in again.files)
    assert (sp.read_text(), pp.read_text()) == after
    assert not (tmp_path / "settings.toml.v1.bak.v1.bak").exists()


def test_missing_files_are_skipped(tmp_path):
    report = migrate.migrate_files(tmp_path / "settings.toml", tmp_path / "profiles.toml", write=True)
    assert [f.status for f in report.files] == ["missing", "missing"] and not report.changed


def test_cli_dry_run_then_write(tmp_path, capsys):
    sp, pp = write_old(tmp_path)
    assert migrate.main(["--home", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "needs migration" in out and "dry run" in out and sp.read_text() == OLD_SETTINGS
    assert migrate.main(["--home", str(tmp_path), "--write"]) == 0
    assert "migrated" in capsys.readouterr().out and "schema = 2" in sp.read_text()
    assert migrate.main(["--home", str(tmp_path)]) == 0
    assert "already schema 2" in capsys.readouterr().out


def test_invalid_toml_is_left_untouched(tmp_path):
    sp, pp = write_old(tmp_path, settings="port = ")
    try:
        migrate.migrate_files(sp, pp, write=True)
        raise AssertionError("expected MigrationError")
    except migrate.MigrationError as e:
        assert "settings.toml" in str(e)
    assert sp.read_text(encoding="utf-8") == "port = " and pp.read_text(encoding="utf-8") == OLD_PROFILES
    assert not (tmp_path / "settings.toml.v1.bak").exists()


def test_config_load_migrates_before_first_parse(tmp_path):
    sp, pp = write_old(tmp_path)
    cfg = Config(sp, pp)
    cfg.load()
    assert cfg.settings.port == 9932 and cfg.settings.global_llamacpp.idle_seconds == 1800
    assert "schema = 2" in sp.read_text() and not cfg.problems
    assert [p.name for p in cfg.models[0].profiles] == ["fast", "plain"]
