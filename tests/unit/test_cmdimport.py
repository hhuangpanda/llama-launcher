import json

import pytest

from llama_launcher import cmdimport as ci
from llama_launcher.config import Config, LlamaGlobalOptions, LlamaOptions, ModelEntry, Profile, RuntimeEntry, Settings
from llama_launcher.runtimes import HelpTable

REL = r"C:\llama\llama-server.exe"
LOCAL = r"C:\src\llama.cpp\build-cuda\bin\llama-server.exe"
M = r"C:\models"
BASE = [
    "-t",
    "12",
    "--load-mode",
    "none",
    "--fit",
    "on",
    "--flash-attn",
    "on",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--host",
    "127.0.0.1",
    "--port",
    "9931",
]

ENTRIES = [
    {
        "name": "gemma-qat",
        "command": [
            REL,
            "-m",
            rf"{M}\gemma-qat.gguf",
            "--ctx-size",
            "131072",
            *BASE,
            "--mmproj",
            rf"{M}\gemma-mmproj.gguf",
            "-md",
            rf"{M}\mtp-gemma.gguf",
            "--spec-type",
            "draft-mtp",
            "--temp",
            "1.0",
            "--alias",
            "gemma-qat",
        ],
    },
    {
        "name": "qwen-general",
        "command": [
            REL,
            "-m",
            rf"{M}\qwen.gguf",
            "--ctx-size",
            "196608",
            *BASE,
            "--chat-template-kwargs",
            '{"preserve_thinking":true}',
            "--temp",
            "1.0",
        ],
    },
    {
        "name": "qwen-kvq4",
        "command": [
            LOCAL,
            "-m",
            rf"{M}\qwen.gguf",
            "--ctx-size",
            "102400",
            *BASE[:-6],
            "--cache-type-v",
            "q4_0",
            "--host",
            "127.0.0.1",
            "--port",
            "9931",
            "--alias",
            "qwen-kvq4",
            "--temp",
            "0.6",
        ],
    },
]


@pytest.fixture
def run(release_help):
    def _run(entries=ENTRIES, settings=None, models=None, replace=False):
        return ci.plan(
            ci.load_entries(json.dumps(entries)),
            settings or Settings(),
            models or [],
            lambda exe: release_help,
            replace,
        )

    return _run


def by_name(p):
    return {r.name: r for r in p.results}


def test_new_import(run):
    p = run()
    r = by_name(p)
    assert [x.status for x in p.results] == ["new"] * 3
    assert all(x.exact for x in p.results), [(x.name, x.exact) for x in p.results]
    s = p.settings
    assert [(x.name, x.path) for x in s.runtimes] == [
        ("llama", r"C:\llama"),
        ("build-cuda", r"C:\src\llama.cpp\build-cuda\bin"),
    ]
    assert s.default_runtimes == {"llamacpp": "llama"} and s.model_folders == [M]
    assert (
        s.global_llamacpp.args == "-t 12 --load-mode none --fit on --flash-attn on"
        and s.global_llamacpp.cache_type_k == "q8_0"
    )
    assert s.global_llamacpp.cache_type_v == ""  # differs between commands -> stays per profile
    gemma = next(m for m in p.models if m.file.endswith("gemma-qat.gguf"))
    assert gemma.profiles[0].llamacpp.mmproj.endswith("gemma-mmproj.gguf")
    assert gemma.profiles[0].llamacpp.draft.endswith("mtp-gemma.gguf")
    assert gemma.profiles[0].alias == "" and gemma.profiles[0].llamacpp.ctx_size == 131072
    q4 = next(m for m in p.models if m.file.endswith("qwen.gguf")).profile("qwen-kvq4")
    assert (q4.runtime, q4.llamacpp.cache_type_v, q4.alias) == ("build-cuda", "q4_0", "qwen-kvq4")
    assert "--host" not in q4.args and p.notes == [
        "ignored --host, --port in the commands: llama-launcher sets these itself"
    ]
    assert "'{\"preserve_thinking\":true}'" in r["qwen-general"].profile.args


def test_lora_goes_on_its_profile_only(run):
    lora = rf"{M}\qwen-LoRA.gguf"
    entries = [*ENTRIES[:2], {**ENTRIES[1], "name": "qwen-lora", "command": [*ENTRIES[1]["command"], "--lora", lora]}]
    p = run(entries)
    qwen = next(m for m in p.models if m.file.endswith("qwen.gguf"))
    assert qwen.profile("qwen-lora").llamacpp.lora == lora and qwen.profile("qwen-general").llamacpp.lora == ""
    assert "--lora" not in qwen.profile("qwen-lora").args and all(x.exact for x in p.results)
    assert {x.status for x in run(entries, settings=p.settings, models=p.models).results} == {"unchanged"}


def test_rerun_is_unchanged_and_adds_nothing(run):
    first = run()
    again = run(settings=first.settings, models=first.models)
    assert {x.status for x in again.results} == {"unchanged"}
    assert not again.has_changes and again.setting_changes == []
    assert len(again.settings.runtimes) == 2 and sum(len(m.profiles) for m in again.models) == 3


def test_conflict_skipped_unless_replace(run):
    first = run()
    edited = json.loads(json.dumps(ENTRIES))
    edited[1]["command"][edited[1]["command"].index("196608")] = "65536"
    p = run(edited, first.settings, first.models)
    assert by_name(p)["qwen-general"].status == "conflict"
    assert next(m for m in p.models if m.file.endswith("qwen.gguf")).profile("qwen-general").llamacpp.ctx_size == 196608
    p = run(edited, first.settings, first.models, replace=True)
    assert by_name(p)["qwen-general"].status == "replaced"
    assert next(m for m in p.models if m.file.endswith("qwen.gguf")).profile("qwen-general").llamacpp.ctx_size == 65536


def test_existing_runtime_and_folder_matched_by_path(run):
    s = Settings(
        runtimes=[RuntimeEntry("release", r"C:\LLAMA")],
        default_runtimes={"llamacpp": "release"},
        model_folders=["C:\\"],
    )
    p = run(settings=s)
    assert [x.name for x in p.settings.runtimes] == ["release", "build-cuda"] and p.settings.model_folders == ["C:\\"]


def test_mmproj_goes_on_its_profile(run):
    existing = [
        ModelEntry(rf"{M}\gemma-qat.gguf", profiles=[Profile("x", llamacpp=LlamaOptions(mmproj=rf"{M}\other.gguf"))])
    ]
    r = by_name(run(models=existing))["gemma-qat"]
    assert r.profile.llamacpp.mmproj.endswith("gemma-mmproj.gguf") and "--mmproj" not in r.profile.args and r.exact
    assert existing[0].profiles[0].llamacpp.mmproj.endswith("other.gguf")


@pytest.mark.parametrize(
    "entries,msg",
    [
        ([{"name": "a", "command": [REL, "--temp", "1"]}], "no -m/--model"),
        ([{"name": "a", "command": [REL, "-m", "x.gguf"]}, {"name": "a", "command": [REL, "-m", "X.gguf"]}], "twice"),
    ],
)
def test_entry_errors(run, entries, msg):
    p = run(entries)
    assert p.results[-1].status == "error" and msg in p.results[-1].detail


def test_string_command_and_bad_json():
    e = ci.load_entries(json.dumps([{"name": "a", "command": r'C:\llama\llama-server.exe -m "C:\my models\a.gguf"'}]))
    assert e[0].argv == [REL, "-m", r"C:\my models\a.gguf"]
    with pytest.raises(ci.CommandImportError, match="needs"):
        ci.load_entries('[{"name": "a"}]')
    with pytest.raises(ci.CommandImportError, match="not valid JSON"):
        ci.load_entries("{")


def test_cli_dry_run_writes_nothing_then_write(tmp_path, monkeypatch, capsys, release_help):
    monkeypatch.setattr(ci.RuntimeProbe, "info", lambda self, rt: type("I", (), {"help_table": release_help})())
    f = tmp_path / "in.json"
    f.write_text(json.dumps(ENTRIES))
    home = tmp_path / "home"
    assert ci.main([str(f)]) == 0
    out = capsys.readouterr().out
    assert "+ new" in out and "dry run: nothing written" in out
    assert "gemma-qat" not in (home / "profiles.toml").read_text()
    assert ci.main([str(f), "--write"]) == 0
    cfg = Config(home / "settings.toml", home / "profiles.toml")
    cfg.load()
    assert sum(len(m.profiles) for m in cfg.models) == 3
    before = (home / "profiles.toml").read_text()
    assert ci.main([str(f), "--write"]) == 0
    assert "nothing to write" in capsys.readouterr().out and (home / "profiles.toml").read_text() == before


def test_global_flag_missing_from_command_is_unset(run):
    p = run(settings=Settings(global_llamacpp=LlamaGlobalOptions(args="--fit on --mlock")))
    r = by_name(p)["qwen-general"]
    assert r.profile.unset == ["--mlock"] and "--fit" not in r.profile.args and r.exact


def test_bom_from_powershell_pipe_accepted():
    e = ci.load_entries("﻿" + json.dumps([{"name": "a", "command": [REL, "-m", "x.gguf"]}]))
    assert e[0].name == "a"


BASALT_EXE = r"C:\Users\huang\basalt\bin\basalt.exe"
STRATA_EXE = r"C:\Users\huang\rustingstrata\rustingstrata-windows-x86_64.exe"


def basalt_entry(name="basalt-a", model=r"C:\models\a.basalt", alias="Alias-A"):
    return {
        "name": name,
        "engine": "basalt",
        "command": [
            BASALT_EXE,
            "serve",
            model,
            "--alias",
            alias,
            "--host",
            "127.0.0.1",
            "--port",
            "9931",
            "--max-context",
            "262144",
            "--max-running",
            "2",
            "--kv",
            "nvfp4",
            "--prefill",
            "8192",
            "--spec",
            "4",
            "--mtp-window",
            "8192",
            "--temperature",
            "1.0",
        ],
    }


def strata_entry(name="strata-a", model=r"C:\models\s.gguf", alias="Alias-S", engine="rustingstrata"):
    item = {
        "name": name,
        "command": [
            STRATA_EXE,
            "serve",
            "--addr",
            "127.0.0.1:9931",
            "--model",
            model,
            "--alias",
            alias,
            "--ctx",
            "131072",
            "--threads",
            "12",
            "--gpu",
            "--kv",
            "q8",
            "--parallel",
            "1",
            "--mtp",
            "2",
            "--mmproj",
            r"C:\models\mm.gguf",
            "--temp",
            "1.0",
        ],
    }
    if engine:
        item["engine"] = engine
    if engine != "llamacpp":
        item["env"] = {"STRATA_NO_UPDATE_CHECK": "1", "STRATA_IMAGE_MIN_TOKENS": "1024"}
    return item


def test_basalt_export_import_promotes_shared_flags_and_maps_fields(run):
    entries = [basalt_entry(), basalt_entry("basalt-b", r"C:\models\b.basalt", "Alias-B")]
    p = run(entries, settings=Settings(), models=[])
    assert [r.status for r in p.results] == ["new", "new"] and all(r.exact for r in p.results)
    s = p.settings
    assert [(r.name, r.engine, r.path) for r in s.runtimes] == [("basalt", "basalt", r"C:\Users\huang\basalt\bin")]
    assert s.default_runtimes == {"basalt": "basalt"} and s.model_folders == [r"C:\models"]
    assert s.global_basalt.args == "--prefill 8192"  # sampling and MTP stay per profile
    a = next(m for m in p.models if m.file.endswith("a.basalt")).profile("basalt-a")
    assert a.engine == "basalt" and a.alias == "Alias-A" and a.runtime == ""
    assert (a.basalt.context, a.basalt.kv, a.basalt.slots) == (262144, "nvfp4", 2)
    assert a.args == "--spec 4 --mtp-window 8192 --temperature 1.0"
    again = run(entries, settings=p.settings, models=p.models)
    assert {r.status for r in again.results} == {"unchanged"} and not again.has_changes
    assert again.notes and "ignored --host, --port" in again.notes[0]


def test_strata_export_import_maps_fields_env_and_infers_engine(run):
    entries = [strata_entry(engine="")]  # no engine: inferred from the exe name
    p = run(entries, settings=Settings(), models=[])
    r = p.results[0]
    assert r.status == "new" and r.exact and r.profile.engine == "rustingstrata"
    s = p.settings
    assert [(x.name, x.engine, x.path) for x in s.runtimes] == [
        ("rustingstrata", "rustingstrata", r"C:\Users\huang\rustingstrata")
    ]
    assert s.default_runtimes == {"rustingstrata": "rustingstrata"}
    prof = r.profile
    opts = prof.rustingstrata
    assert prof.alias == "Alias-S" and prof.runtime == ""
    assert (opts.context, opts.kv, opts.slots, opts.threads) == (131072, "q8", 1, 12)
    assert opts.mmproj == r"C:\models\mm.gguf"
    assert prof.args == "--gpu --mtp 2 --temp 1.0"
    assert prof.env == ["STRATA_NO_UPDATE_CHECK=1", "STRATA_IMAGE_MIN_TOKENS=1024"]
    assert p.notes and "ignored --addr" in p.notes[0]
    again = run(entries, settings=p.settings, models=p.models)
    assert again.results[0].status == "unchanged" and not again.has_changes and again.results[0].exact


def test_export_mix_keeps_engine_globals_separate(run):
    entries = [*ENTRIES, basalt_entry(), basalt_entry("basalt-b", r"C:\models.basalt", "Alias-B"), strata_entry()]
    p = run(entries)
    assert {r.name: r.status for r in p.results} == {**{e["name"]: "new" for e in entries}}
    assert all(r.exact for r in p.results)
    assert p.settings.global_llamacpp.args.startswith("-t 12")
    assert p.settings.global_basalt.args == "--prefill 8192"
    assert p.settings.default_runtimes == {"llamacpp": "llama", "basalt": "basalt", "rustingstrata": "rustingstrata"}


def test_unknown_engine_and_bad_env_are_errors():
    with pytest.raises(ci.CommandImportError, match="env"):
        ci.load_entries(json.dumps([{"name": "a", "command": [REL], "env": {"A": 1}}]))
    p = ci.plan(
        ci.load_entries(json.dumps([{"name": "a", "engine": "nope", "command": [REL, "-m", "x.gguf"]}])),
        Settings(),
        [],
        lambda exe: HelpTable(),
    )
    assert p.results[0].status == "error" and "unknown engine 'nope'" in p.results[0].detail


def test_profile_only_basalt_flags_are_pruned_from_global_args(run):
    s = Settings()
    s.global_basalt.args = "--prefill 8192 --temperature 1.0 --spec 4 --mtp-window 8192 --top-p 0.95"
    p = run([basalt_entry()], settings=s, models=[])
    assert p.settings.global_basalt.args == "--prefill 8192"
    assert any("removed profile-only flags from global basalt args" in c for c in p.setting_changes)
    prof = p.results[0].profile
    assert "--temperature 1.0" in prof.args and "--spec 4" in prof.args and "--mtp-window 8192" in prof.args
    assert p.results[0].exact
    again = run([basalt_entry()], settings=p.settings, models=p.models)
    assert not again.has_changes and again.results[0].status == "unchanged"


def test_strata_sampling_and_mtp_flags_stay_profile_only(run):
    e1 = strata_entry()
    e2 = strata_entry("strata-b", r"C:\models\s2.gguf", "Alias-S2")
    for e in (e1, e2):
        e["command"] = [*e["command"], "--mtp", "2", "--spec-type", "ngram-mod", "--temp", "1.0"]
    p = run([e1, e2], settings=Settings(), models=[])
    assert all(r.exact for r in p.results)
    assert p.settings.global_rustingstrata.args == "--gpu"
    prof = p.results[0].profile
    assert "--mtp 2" in prof.args and "--spec-type ngram-mod" in prof.args and "--temp 1.0" in prof.args
    assert "--mtp" not in p.settings.global_rustingstrata.args and "--temp" not in p.settings.global_rustingstrata.args
