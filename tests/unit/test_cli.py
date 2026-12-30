import json
import socket
import subprocess
import sys

import gguf_builder as gb
import pytest
from conftest import FIXTURES
from helpers import free_port

from llama_launcher import __version__, cli, ipc, launch
from llama_launcher.config import Config, LlamaGlobalOptions, LlamaOptions, ModelEntry, Profile, RuntimeEntry
from llama_launcher.logs import LogTail, prev_path, tail_lines


# CLI1
def test_parse_ctx():
    assert ipc.parse_ctx("32768") == 32768
    assert ipc.parse_ctx("32k") == 32768
    assert ipc.parse_ctx("128K") == 131072
    assert ipc.parse_ctx("1m") == 1048576
    assert ipc.parse_ctx(" 64 k ") == 65536
    for bad in ("", "0", "-10", "abc", "32g", "0k", "32.5k"):
        with pytest.raises(ValueError):
            ipc.parse_ctx(bad)


# CLI2
def test_resolve_profile(tmp_path):
    llm = gb.llm_folder(tmp_path / "LLM")
    swift = str(llm / "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS.gguf")
    missing = str(llm / "gone.gguf")
    models = [
        ModelEntry(
            swift,
            profiles=[
                Profile("swift-orca", llamacpp=LlamaOptions(ctx_size=102400)),
                Profile("mtp"),
            ],
        ),
        ModelEntry(missing, profiles=[Profile("only")]),
    ]
    from llama_launcher import catalog

    entries = catalog.scan([str(llm)], catalog.InfoCache(tmp_path / "cache.json"))
    rows = launch.model_rows(models, entries)

    # Exact model/profile (with or without spaces around /)
    row, prof = ipc.resolve_profile(rows, "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS/mtp")
    assert prof.name == "mtp" and row.model.file == swift
    row, prof = ipc.resolve_profile(rows, "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS / swift-orca")
    assert prof.name == "swift-orca"

    # Unique prefix/substring on model
    row, prof = ipc.resolve_profile(rows, "Qwen3.6")
    assert "Qwen3.6" in row.model.file and prof.name == "default_profile"
    row, prof = ipc.resolve_profile(rows, "Swift/mtp")
    assert prof.name == "mtp"

    # Unique profile name across all models
    row, prof = ipc.resolve_profile(rows, "swift-orca")
    assert prof.name == "swift-orca" and row.model.file == swift

    # Multi-profile model without specifying profile -> clear error listing options
    with pytest.raises(ValueError, match="multiple profiles"):
        ipc.resolve_profile(rows, "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS")

    # Ambiguous model substring
    with pytest.raises(ValueError, match="ambiguous model"):
        ipc.resolve_profile(rows, "Qwen3.8")

    # Ambiguous profile name across models
    with pytest.raises(ValueError, match="exists on multiple models"):
        ipc.resolve_profile(rows, "default_profile")

    # Missing model file
    with pytest.raises(ValueError, match="missing"):
        ipc.resolve_profile(rows, "gone/only")

    # Unknown target
    with pytest.raises(ValueError, match="no model or profile"):
        ipc.resolve_profile(rows, "does-not-exist")

    # Missing model with same prefix does not make an existing model ambiguous
    m_missing = ModelEntry(str(llm / "qwen-old.gguf"), profiles=[Profile("p1")])
    m_exists = ModelEntry(swift, profiles=[Profile("default_profile"), Profile("fast")])
    mixed = [launch.ModelRow(m_missing, False, False), launch.ModelRow(m_exists, False, True)]
    row, prof = ipc.resolve_profile(mixed, "qwen")
    assert row.model.file == swift and prof.name == "default_profile"

    # matches_running allows stopping by model name even when default_profile exists and another profile runs
    rk = launch.ProfileKey.of(m_exists, m_exists.profiles[1])
    assert ipc.matches_running(launch.stem(swift), mixed, rk)
    assert not ipc.matches_running("default_profile", mixed, rk)
    assert not ipc.matches_running(f"{launch.stem(swift)}/default_profile", mixed, rk)
    # Also works if the running profile was renamed/removed in config
    renamed = [launch.ModelRow(ModelEntry(swift, profiles=[Profile("other")]), False, True)]
    assert ipc.matches_running(f"{launch.stem(swift)}/fast", renamed, rk)


# L7
def test_tail_lines_and_read_tail(tmp_path):
    log = tmp_path / "server.log"
    # Exceed the 64 KiB backward chunk size to test multi-chunk reading.
    all_lines = [f"line-{i:04d} " + ("x" * 100) for i in range(1000)]
    log.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    assert tail_lines(log, 5) == all_lines[-5:]
    assert tail_lines(log, 800) == all_lines[-800:]
    assert tail_lines(log, 0) == []
    assert tail_lines(tmp_path / "nope.log", 5) == []

    lt = LogTail(log)
    initial = lt.read_tail(3)
    assert initial == "\n".join(all_lines[-3:]) + "\n"
    assert lt.read() == (False, "")

    with open(log, "a", encoding="utf-8") as f:
        f.write("after-1\nafter-2\n")
    assert lt.read() == (False, "after-1\nafter-2\n")

    # Rotation resets and delivers the new content
    log.write_text("# new run\nhello\n", encoding="utf-8")
    assert lt.read() == (True, "# new run\nhello\n")


# CLI3
def test_cli_does_not_import_pyside6():
    """Keep CLI startup fast (~30ms) and avoid pulling Qt into llama-launcher-cli.exe."""
    code = "import sys, llama_launcher.cli; assert not any(m.startswith('PySide6') for m in sys.modules)"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# CLI4
def test_offline_status_profiles_and_logs(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("LLAMA_LAUNCHER_HOME", str(home))
    pipe = "llama-launcher-test-offline-none"
    llm = gb.llm_folder(tmp_path / "LLM")
    port = free_port()

    cfg = Config(home / "settings.toml", home / "profiles.toml")
    cfg.load()
    cfg.settings.port = port
    cfg.settings.model_folders = [str(llm)]
    cfg.settings.runtimes = [RuntimeEntry("fake", str(FIXTURES))]
    cfg.settings.global_llamacpp = LlamaGlobalOptions(idle_mode="off")
    cfg.save_settings()
    swift = str(llm / "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS.gguf")
    cfg.models = [ModelEntry(swift, profiles=[Profile("swift-orca", llamacpp=LlamaOptions(ctx_size=65536))])]
    cfg.save_profiles()

    # Offline status: stopped
    assert cli.main(["--pipe", pipe, "status", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["tray_running"] is False and st["state"] == "stopped" and st["port"] == port

    # Offline status: external server holding the port
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    try:
        assert cli.main(["--pipe", pipe, "status"]) == 0
        out = capsys.readouterr().out
        assert "Another server is using the port" in out and "tray not running" in out
        # Offline stop refuses external server
        assert cli.main(["--pipe", pipe, "stop"]) == 1
        assert "external server" in capsys.readouterr().err
    finally:
        srv.close()

    # Offline profiles
    assert cli.main(["--pipe", pipe, "profiles", "--json"]) == 0
    profs = json.loads(capsys.readouterr().out)
    swift_prof = next(p for p in profs if p["name"] == "swift-orca")
    assert swift_prof["ctx"] == 65536 and swift_prof["ctx_text"] == "64k"

    # Logs: missing, then present, then --prev
    assert cli.main(["--pipe", pipe, "logs"]) == 1
    capsys.readouterr()

    log_dir = home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "server.log"
    log_file.write_text("a\nb\nc\nd\ne\n", encoding="utf-8")
    prev_path(log_file).write_text("prev-1\nprev-2\n", encoding="utf-8")

    assert cli.main(["--pipe", pipe, "logs", "-n", "2"]) == 0
    assert capsys.readouterr().out == "d\ne\n"

    assert cli.main(["--pipe", pipe, "logs", "--prev"]) == 0
    assert capsys.readouterr().out == "prev-1\nprev-2\n"

    # --app reads app.log / app.prev.log
    app_log = log_dir / "app.log"
    app_log.write_text("app-1\napp-2\n", encoding="utf-8")
    prev_path(app_log).write_text("app-prev\n", encoding="utf-8")
    assert cli.main(["--pipe", pipe, "logs", "--app"]) == 0
    assert capsys.readouterr().out == "app-1\napp-2\n"
    assert cli.main(["--pipe", pipe, "logs", "--app", "--prev"]) == 0
    assert capsys.readouterr().out == "app-prev\n"

    # Offline status surfaces config parse errors instead of falling back to defaults
    (home / "settings.toml").write_text('port = "bad"\n', encoding="utf-8")
    assert cli.main(["--pipe", pipe, "status"]) == 1
    assert "config error:" in capsys.readouterr().err


# CLI7
@pytest.mark.parametrize("bad", ["0", "-5", "inf", "nan"])
def test_start_rejects_invalid_timeout(bad, capsys):
    assert cli.main(["start", "demo", "--timeout", bad]) == 1
    assert "--timeout must be a positive finite number" in capsys.readouterr().err


# U16
def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


# U17
def test_config_skips_profile_name_with_slash(tmp_path):
    cfg = Config(tmp_path / "settings.toml", tmp_path / "profiles.toml")
    cfg.load()
    cfg.profiles_path.write_text(
        'schema = 2\n[[models]]\nfile = "C:\\\\m.gguf"\n[[models.profiles]]\nname = "bad/name"\n'
        '[[models.profiles]]\nname = "good"\n',
        encoding="utf-8",
    )
    cfg.load()
    assert [p.name for p in cfg.models[0].profiles] == ["good"]
    assert any("cannot contain '/'" in p for p in cfg.problems)


# CLI5
def test_start_auto_launches_tray(monkeypatch, capsys):
    launched = []
    running = {"up": False}

    class FakeProc:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("llama-launcher", timeout)

    def fake_launch():
        launched.append(True)
        running["up"] = True
        return FakeProc()

    seen_req = {}

    def fake_request(payload, *, name=None, connect_timeout=1.0, timeout=10.0):
        seen_req.update(payload)
        return {
            "ok": True,
            "status": {
                "tray_running": True,
                "state": "running",
                "headline": "Running demo / p",
                "port": 8080,
                "base_url": "http://127.0.0.1:8080",
            },
        }

    monkeypatch.setattr(cli.ipc, "is_running", lambda name=None: running["up"])
    monkeypatch.setattr(cli, "launch_tray", fake_launch)
    monkeypatch.setattr(cli.ipc, "request", fake_request)

    assert cli.main(["start", "demo", "--ctx", "32k"]) == 0
    assert launched == [True]
    assert seen_req == {"cmd": "start", "target": "demo", "ctx": 32768, "wait": True, "timeout": 30.0}
    assert "Running demo / p" in capsys.readouterr().out


def test_open_launches_tray_when_not_running(monkeypatch, capsys):
    launched = []
    running = {"up": False}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("llama-launcher", timeout)

    def fake_launch():
        launched.append(True)
        running["up"] = True
        return FakeProc()

    def fake_request(payload, **kw):
        raise ipc.ServerNotRunningError("not running")

    monkeypatch.setattr(cli.ipc, "request", fake_request)
    monkeypatch.setattr(cli.ipc, "is_running", lambda name=None: running["up"])
    monkeypatch.setattr(cli, "launch_tray", fake_launch)

    assert cli.main(["open"]) == 0
    assert launched == [True]
    assert "Started llama-launcher" in capsys.readouterr().out
