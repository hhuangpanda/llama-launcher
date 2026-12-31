"""Engine adapters: command lines, env, validation, and per-engine options."""

from llama_launcher import launch
from llama_launcher.config import (
    BasaltOptions,
    LlamaGlobalOptions,
    LlamaOptions,
    ModelEntry,
    Profile,
    Settings,
    StrataOptions,
)
from llama_launcher.engines import get_engine
from llama_launcher.runtimes import HelpTable, Runtime, VersionInfo


def value(spec, *names):
    for n in names:
        if n in spec.argv:
            return spec.argv[spec.argv.index(n) + 1]
    return None


def count(spec, *names):
    return sum(spec.argv.count(n) for n in names)


def basalt_build(tmp_path, profile=None, settings=None, **kw):
    model = tmp_path / "qwen.basalt"
    model.write_bytes(b"BASALT")
    s = settings or Settings()
    if settings is None:
        s.global_basalt.idle_mode = "off"
    rt = Runtime("basalt", str(tmp_path), command_prefix=["basalt.exe"], engine="basalt")
    p = profile or Profile("p", engine="basalt")
    return launch.build(s, ModelEntry(str(model)), p, rt, HelpTable(), base_env={"PATH": "x"}, **kw)


def strata_build(tmp_path, profile=None, settings=None, **kw):
    model = tmp_path / "qwen.gguf"
    model.write_bytes(b"GGUF")
    s = settings or Settings()
    if settings is None:
        s.global_rustingstrata.idle_mode = "off"
    rt = Runtime("strata", str(tmp_path), command_prefix=["strata.exe"], engine="rustingstrata")
    p = profile or Profile("p", engine="rustingstrata")
    return launch.build(s, ModelEntry(str(model)), p, rt, HelpTable(), base_env={"PATH": "x"}, **kw)


# basalt command shape
def test_basalt_argv_shape(tmp_path):
    p = Profile(
        "p",
        engine="basalt",
        llamacpp=LlamaOptions(ctx_size=1234),  # inactive block ignored
        basalt=BasaltOptions(context=262144, kv="nvfp4", slots=2),
        args="--prefill 8192",
    )
    s = basalt_build(tmp_path, p)
    assert s.ok, s.diagnostics
    assert s.argv[:5] == ["basalt.exe", "serve", str(tmp_path / "qwen.basalt"), "--host", "127.0.0.1"]
    assert value(s, "--port") == "9931"
    assert value(s, "--alias") == "qwen"
    assert value(s, "--max-context") == "262144"
    assert value(s, "--kv") == "nvfp4"
    assert value(s, "--max-running") == "2"
    assert "--idle-unload" not in s.argv
    assert s.argv[-2:] == ["--prefill", "8192"]
    assert "--ctx-size" not in s.argv and "--model" not in s.argv


def test_basalt_idle_unload_flag(tmp_path):
    s = Settings()
    s.global_basalt.idle_mode = "unload"
    s.global_basalt.idle_seconds = 600
    spec = basalt_build(tmp_path, settings=s)
    assert value(spec, "--idle-unload") == "600" and spec.idle_mode == "unload"
    prof = Profile("p", engine="basalt", basalt=BasaltOptions(idle_mode="off"))
    assert "--idle-unload" not in basalt_build(tmp_path, prof, settings=s).argv


def test_basalt_rejects_gguf_and_reserved(tmp_path):
    model = tmp_path / "qwen.gguf"
    model.write_bytes(b"GGUF")
    rt = Runtime("basalt", str(tmp_path), command_prefix=["basalt.exe"], engine="basalt")
    s = launch.build(Settings(), ModelEntry(str(model)), Profile("p", engine="basalt"), rt, HelpTable())
    assert not s.ok and ".basalt" in s.diagnostics[0].message
    p = Profile("p", engine="basalt", args="--host 0.0.0.0 --port 1 --model x")
    s = basalt_build(tmp_path, p)
    assert not s.ok and sum("managed by llama-launcher" in d.message for d in s.diagnostics) == 3


def test_basalt_key_uses_file_flag(tmp_path):
    s = Settings(api_key="dummy")
    s.global_basalt.idle_mode = "off"
    spec = basalt_build(tmp_path, settings=s)
    assert spec.api_key == "dummy" and spec.key_file_flag == "--api-key-file"
    assert "dummy" not in " ".join(spec.argv)


# rustingstrata command shape
def test_strata_argv_and_env(tmp_path):
    p = Profile(
        "p",
        engine="rustingstrata",
        rustingstrata=StrataOptions(context=131072, kv="q8", slots=1, threads=12, mmproj=str(tmp_path / "mm.gguf")),
        args="--gpu --chunk 4096",
    )
    (tmp_path / "mm.gguf").write_bytes(b"GGUF")
    s = Settings(api_key="dummy", listen="127.0.0.1")
    s.global_rustingstrata.idle_mode = "off"
    spec = strata_build(tmp_path, p, settings=s)
    assert spec.ok, spec.diagnostics
    assert spec.argv[:4] == ["strata.exe", "serve", "--addr", "127.0.0.1:9931"]
    assert value(spec, "--model") == str(tmp_path / "qwen.gguf")
    assert value(spec, "--alias") == "qwen"
    assert value(spec, "--ctx") == "131072"
    assert value(spec, "--kv") == "q8"
    assert value(spec, "--parallel") == "1"
    assert value(spec, "--threads") == "12"
    assert value(spec, "--mmproj") == str(tmp_path / "mm.gguf")
    assert "--auto-unload" not in spec.argv
    assert spec.argv[-3:] == ["--gpu", "--chunk", "4096"]
    assert spec.env == {"PATH": "x", "STRATA_API_KEY": "dummy"} and "dummy" not in spec.argv


def test_strata_idle_unload_and_single_listen(tmp_path):
    s = Settings(listen="127.0.0.1,100.64.0.1")
    s.global_rustingstrata.idle_mode = "unload"
    s.global_rustingstrata.idle_seconds = 1800
    spec = strata_build(tmp_path, settings=s)
    assert value(spec, "--auto-unload") == "1800"
    assert any("one address" in d.message for d in spec.diagnostics)


def test_strata_rejects_basalt_file(tmp_path):
    bad = tmp_path / "qwen.basalt"
    bad.write_bytes(b"x")
    rt = Runtime("strata", str(tmp_path), command_prefix=["strata.exe"], engine="rustingstrata")
    s = launch.build(Settings(), ModelEntry(str(bad)), Profile("p", engine="rustingstrata"), rt, HelpTable())
    assert not s.ok and ".gguf" in s.diagnostics[0].message


# schema metadata and version parsing
def test_engine_schemas_and_versions():
    basalt = get_engine("basalt")
    strata = get_engine("rustingstrata")
    llama = get_engine("llamacpp")
    assert basalt.option("kv").flag == "--kv" and basalt.option("context").flag == "--max-context"
    assert [o.key for o in basalt.global_options()] == ["kv", "idle_mode", "idle_seconds"]
    assert [o.key for o in strata.global_options()] == ["kv", "idle_mode", "idle_seconds"]
    assert [o.key for o in llama.global_options()] == ["cache_type_k", "cache_type_v", "idle_mode", "idle_seconds"]
    assert llama.default_ctx_from_model and not basalt.default_ctx_from_model and not strata.default_ctx_from_model
    assert llama.parse_version("v0.7.3").label() == "unknown build"  # llama parser keeps its own format
    assert basalt.parse_version("v0.7.3").label() == "v0.7.3"
    assert strata.parse_version("rustingstrata 1.8.2\n").label() == "1.8.2"
    assert VersionInfo("x", 11860, "abc").label() == "b11860 (abc)"


def test_global_kv_inherited_overridden_and_unset(tmp_path):
    s = Settings()
    s.global_basalt.idle_mode = "off"
    s.global_basalt.kv = "int8"
    assert value(basalt_build(tmp_path, settings=s), "--kv") == "int8"
    assert (
        value(basalt_build(tmp_path, Profile("p", engine="basalt", basalt=BasaltOptions(kv="nvfp4")), s), "--kv")
        == "nvfp4"
    )
    assert value(basalt_build(tmp_path, Profile("p", engine="basalt", unset=["--kv"]), s), "--kv") is None

    s.global_rustingstrata.idle_mode = "off"
    s.global_rustingstrata.kv = "q8"
    assert value(strata_build(tmp_path, settings=s), "--kv") == "q8"
    assert (
        value(
            strata_build(tmp_path, Profile("p", engine="rustingstrata", rustingstrata=StrataOptions(kv="turbo4")), s),
            "--kv",
        )
        == "turbo4"
    )
    assert value(strata_build(tmp_path, Profile("p", engine="rustingstrata", unset=["--kv"]), s), "--kv") is None


def test_one_shot_context_uses_engine_flag(tmp_path):
    s = basalt_build(tmp_path, ctx_override=32768)
    assert value(s, "--max-context") == "32768"
    s = strata_build(tmp_path, ctx_override=65536)
    assert value(s, "--ctx") == "65536"


def test_llama_global_ctx_helper():
    assert launch.global_ctx("llamacpp", "-c 4096") == 4096
    assert launch.global_ctx("basalt", "--max-context 8192") == 8192
    assert launch.global_ctx("rustingstrata", "--ctx 2048") == 2048
    assert launch.global_ctx("rustingstrata", "--ctx-size 2048") == 0


def test_settings_global_ignored_for_other_engine(tmp_path):
    s = Settings()
    s.global_llamacpp.args = "--flash-attn on"
    s.global_llamacpp.idle_mode = "sleep"
    spec = basalt_build(tmp_path, settings=s)
    assert "--flash-attn" not in spec.argv and "--sleep-idle-seconds" not in spec.argv


def test_config_per_engine_roundtrip_and_hidden_blocks(tmp_path):
    from llama_launcher.config import Config, RuntimeEntry

    cfg = Config(tmp_path / "settings.toml", tmp_path / "profiles.toml")
    cfg.load()
    cfg.settings.runtimes = [
        RuntimeEntry("llama", r"C:\llama", "llamacpp"),
        RuntimeEntry("bs", r"C:\basalt\bin", "basalt"),
        RuntimeEntry("st", r"C:\strata", "rustingstrata"),
    ]
    cfg.settings.default_runtimes = {"llamacpp": "llama", "basalt": "bs"}
    cfg.settings.global_basalt.args = "--kv nvfp4"
    cfg.settings.global_basalt.idle_seconds = 1200
    cfg.settings.global_rustingstrata.idle_mode = "off"
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    prof = Profile(
        "dual",
        engine="rustingstrata",
        llamacpp=LlamaOptions(ctx_size=4096),
        rustingstrata=StrataOptions(context=8192, kv="q8", threads=8),
    )
    cfg.models = [ModelEntry(str(model), profiles=[prof])]
    cfg.save_settings()
    cfg.save_profiles()
    cfg.load()
    assert [(r.name, r.engine) for r in cfg.settings.runtimes] == [
        ("llama", "llamacpp"),
        ("bs", "basalt"),
        ("st", "rustingstrata"),
    ]
    assert cfg.settings.default_runtimes == {"llamacpp": "llama", "basalt": "bs"}
    assert cfg.settings.global_basalt.args == "--kv nvfp4" and cfg.settings.global_basalt.idle_seconds == 1200
    assert cfg.settings.global_rustingstrata.idle_mode == "off" and cfg.settings.global_llamacpp.idle_mode == "sleep"
    p = cfg.models[0].profiles[0]
    assert p.engine == "rustingstrata" and p.options.context == 8192 and p.options.kv == "q8"
    assert p.llamacpp.ctx_size == 4096  # hidden engine block survived the round trip
    assert cfg.models[0].profiles[0].invalid == {}


def test_bad_engine_kv_and_unknown_engine(tmp_path):
    from llama_launcher.config import Config

    cfg = Config(tmp_path / "settings.toml", tmp_path / "profiles.toml")
    cfg.load()
    cfg.profiles_path.write_text(
        "schema = 2\n"
        "[[models]]\nfile = 'a.gguf'\n"
        "[[models.profiles]]\nname = 'bad-kv'\nengine = 'basalt'\n"
        "[models.profiles.basalt]\nkv = 'q8_0'\n"
        "[[models.profiles]]\nname = 'bad-engine'\nengine = 'nope'\n"
        "[[models.profiles]]\nname = 'ok'\nengine = 'rustingstrata'\n"
        "[models.profiles.rustingstrata]\nkv = 'q8'\n",
        encoding="utf-8",
    )
    cfg.load()
    bad_kv, bad_engine, ok = cfg.models[0].profiles
    assert "kv" in bad_kv.basalt.invalid and bad_kv.basalt.kv == ""
    assert "engine" in bad_engine.invalid
    assert not ok.rustingstrata.invalid and ok.rustingstrata.kv == "q8"
    assert len(cfg.problems) == 2


def test_catalog_scans_basalt_and_implicit_profile_uses_basalt(tmp_path):
    import gguf_builder as gb

    from llama_launcher import catalog

    (tmp_path / "m.basalt").write_bytes(b"BASALT")
    gb.model(tmp_path / "m.gguf", "qwen35", 5120)
    entries = catalog.scan([str(tmp_path)])
    kinds = {e.path.split("\\")[-1]: (e.kind, e.info) for e in entries}
    assert kinds["m.basalt"] == (catalog.Kind.MODEL, None)
    rows = {r.model.file.split("\\")[-1]: r for r in launch.model_rows([], entries)}
    assert rows["m.basalt"].implicit and rows["m.basalt"].model.profiles[0].engine == "basalt"
    assert rows["m.gguf"].model.profiles[0].engine == "llamacpp"


def test_runtime_probe_uses_engine_parser(tmp_path):
    import sys

    from llama_launcher.runtimes import RuntimeProbe

    script = tmp_path / "fake_basalt.py"
    script.write_text("import sys; print('v0.7.3' if '--version' in sys.argv else '')")
    rt = Runtime("bs", str(tmp_path), command_prefix=[sys.executable, str(script)], engine="basalt")
    info = RuntimeProbe().info(rt)
    assert info.version.label() == "v0.7.3" and info.help_table.canon == {}
    assert Runtime("x", str(tmp_path), engine="basalt").check().find("basalt.exe") >= 0


def test_llama_global_options_still_work(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    s = Settings(global_llamacpp=LlamaGlobalOptions(idle_mode="off", cache_type_k="q8_0", args="--fit on"))
    rt = Runtime("llama", str(tmp_path), command_prefix=["llama-server.exe"], engine="llamacpp")
    p = Profile("p", llamacpp=LlamaOptions(ctx_size=4096))
    spec = launch.build(s, ModelEntry(str(model)), p, rt, HelpTable(), base_env={"PATH": "x"})
    assert spec.ok and value(spec, "--cache-type-k") == "q8_0" and value(spec, "--ctx-size") == "4096"
    assert count(spec, "--ctx-size") == 1


def test_profile_env_is_passed_and_settings_api_key_wins(tmp_path):
    p = Profile(
        "p",
        engine="rustingstrata",
        env=["FOO=bar", "STRATA_IMAGE_MIN_TOKENS=2048", "STRATA_API_KEY=other"],
    )
    spec = strata_build(tmp_path, p, settings=Settings(api_key="dummy"))
    assert spec.env["FOO"] == "bar" and spec.env["STRATA_IMAGE_MIN_TOKENS"] == "2048"
    assert spec.env["STRATA_API_KEY"] == "dummy" and "STRATA_API_KEY=other" not in spec.argv
    assert spec.env["PATH"] == "x"


def test_bad_env_entry_blocks_only_that_profile(tmp_path):
    from llama_launcher.config import Config

    cfg = Config(tmp_path / "settings.toml", tmp_path / "profiles.toml")
    cfg.load()
    cfg.profiles_path.write_text(
        "schema = 2\n"
        "[[models]]\nfile = 'a.gguf'\n"
        "[[models.profiles]]\nname = 'bad'\nenv = ['NOEQUALS']\n"
        "[[models.profiles]]\nname = 'ok'\nenv = ['X=1']\n",
        encoding="utf-8",
    )
    cfg.load()
    bad, ok = cfg.models[0].profiles
    assert "env" in bad.invalid and bad.env == [] and not ok.invalid and ok.env == ["X=1"]
