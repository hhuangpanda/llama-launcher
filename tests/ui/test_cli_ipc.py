import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import gguf_builder as gb
import pytest
from conftest import FIXTURES
from helpers import FAKE, free_port

from llama_launcher.__main__ import App
from llama_launcher.config import Config, LlamaGlobalOptions, LlamaOptions, ModelEntry, Profile, RuntimeEntry
from llama_launcher.controller import Controller
from llama_launcher.launch import ProfileKey
from llama_launcher.runtimes import Runtime
from llama_launcher.server import ServerManager, State

ROOT = Path(__file__).parents[2]


@pytest.fixture
def cli_env(tmp_path, qtbot, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LLAMA_LAUNCHER_HOME", str(home))
    llm = gb.llm_folder(tmp_path / "LLM")
    cfg = Config(home / "settings.toml", home / "profiles.toml")
    cfg.load()
    cfg.settings.port = free_port()
    cfg.settings.model_folders = [str(llm)]
    cfg.settings.runtimes = [RuntimeEntry("fake", str(FIXTURES))]
    cfg.settings.global_llamacpp = LlamaGlobalOptions(idle_mode="off", args="--flash-attn on")
    cfg.save_settings()
    swift = str(llm / "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS.gguf")
    cfg.models = [
        ModelEntry(
            swift,
            profiles=[
                Profile("swift-orca", llamacpp=LlamaOptions(ctx_size=102400)),
                Profile("mtp", args="--spec-type draft-mtp --spec-draft-n-max 2"),
            ],
        )
    ]
    cfg.save_profiles()
    mgr = ServerManager(home / "logs", home / "cwd", ready_timeout=10, poll=0.05, idle_poll=0.2)
    c = Controller(cfg, mgr, runtime_factory=lambda e: Runtime(e.name, e.path, command_prefix=FAKE, engine=e.engine))
    app = App(c, instance_name=f"llama-launcher-cli-test-{uuid.uuid4().hex}")
    yield app, c, home, llm, swift
    if app.window:
        app.window.dirty = False
        app.window.close()
        app.window.deleteLater()
        qtbot.wait(0)
    c.shutdown()
    app.tray.icon.hide()


def run_cli(qtbot, pipe: str, home: Path, *args: str, timeout: int = 20000) -> tuple[int, str, str]:
    """Run llama_launcher.cli in a real child process while pumping the test's Qt event loop."""
    env = {**os.environ, "LLAMA_LAUNCHER_HOME": str(home), "LLAMA_LAUNCHER_PIPE": pipe}
    proc = subprocess.Popen(
        [sys.executable, "-m", "llama_launcher.cli", *args],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    qtbot.waitUntil(lambda: proc.poll() is not None, timeout=timeout)
    out, err = proc.communicate(timeout=5)
    return proc.returncode, out, err


# CLI6
def test_cli_profiles_status_start_stop_and_tray_equivalence(cli_env, qtbot):
    app, c, home, llm, swift = cli_env
    pipe = app.instance.name

    # 1. Stopped status + profiles list
    code, out, err = run_cli(qtbot, pipe, home, "status", "--json")
    assert code == 0, err
    st = json.loads(out)
    assert st["state"] == "stopped" and st["tray_running"] is True

    code, out, err = run_cli(qtbot, pipe, home, "profiles")
    assert code == 0, err
    assert "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS/swift-orca" in out
    assert "llama.cpp b11860" in out
    assert "100k" in out

    # 2. Start from CLI with one-shot --ctx 32k; verify tray sees it running and isn't marked stale
    c.set_next_ctx(swift, 65536)  # tray has a sticky 64k picked; CLI must ignore/preserve it
    code, out, err = run_cli(qtbot, pipe, home, "start", "swift-orca", "--ctx", "32k")
    assert code == 0, err
    assert c.manager.status.state is State.RUNNING
    assert "32768" in c.manager.status.spec.argv
    assert c.next_ctx(swift) == 65536  # tray picker untouched
    assert not c.is_stale()  # one-shot override shouldn't immediately show 'Restart to apply changes'
    other = str(llm / "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
    c.set_next_ctx(other, 16384)
    assert not c.is_stale()  # picking context for a different model must not mark the running model stale
    assert "Running" in out and "llama.cpp b11860" in out

    # profiles marks the running profile with *
    code, out, err = run_cli(qtbot, pipe, home, "profiles")
    assert code == 0, err
    assert any(line.startswith("* ") and "swift-orca" in line for line in out.splitlines())

    # 2b. Start on an already-running profile is a no-op (keeps the same PID and doesn't reload)
    pid_before = c.manager.status.pid
    code, out, err = run_cli(qtbot, pipe, home, "start", "swift-orca")
    assert code == 0, err
    assert "Already running" in out
    assert c.manager.status.pid == pid_before
    assert "32768" in c.manager.status.spec.argv

    # 3. Restart WITHOUT --ctx: reloads and uses profile default (102400), NOT 32k or tray's 64k
    code, out, err = run_cli(qtbot, pipe, home, "restart")
    assert code == 0, err
    assert c.manager.status.pid != pid_before
    assert "102400" in c.manager.status.spec.argv
    assert "32768" not in c.manager.status.spec.argv
    assert c.next_ctx(swift) == 65536  # still untouched

    # 4. Status reflects Running (idle) once metrics poll runs
    qtbot.waitUntil(lambda: c.manager.status.busy is False, timeout=10000)
    code, out, err = run_cli(qtbot, pipe, home, "status")
    assert code == 0, err
    assert "Running (idle)" in out and "100k" in out

    # 5. Stop with wrong target refuses to stop
    code, out, err = run_cli(qtbot, pipe, home, "stop", "mtp")
    assert code == 1 and "not running" in err
    assert c.manager.status.state is State.RUNNING

    # 6. Stop works cleanly, updates tray, and stopped status does not show stale engine/context
    code, out, err = run_cli(qtbot, pipe, home, "stop")
    assert code == 0, err
    assert "Stopped." in out
    assert c.manager.status.state is State.STOPPED

    code, out, err = run_cli(qtbot, pipe, home, "status")
    assert code == 0, err
    assert "State:   Stopped" in out
    assert "Engine:" not in out and "Context:" not in out

    # 7. Start from tray -> CLI status and logs see it, CLI stop stops it
    c.start(ProfileKey(swift.lower(), "mtp"))
    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)
    code, out, err = run_cli(qtbot, pipe, home, "status", "--json")
    assert code == 0, err
    st = json.loads(out)
    assert st["state"] == "running" and st["profile"]["name"] == "mtp"

    code, out, err = run_cli(qtbot, pipe, home, "logs", "-n", "5")
    assert code == 0, err
    assert out.strip() != ""

    code, out, err = run_cli(qtbot, pipe, home, "stop", "mtp")
    assert code == 0, err
    assert c.manager.status.state is State.STOPPED


# CLI7
def test_cli_start_timeout_and_no_wait(cli_env, qtbot):
    app, c, home, llm, swift = cli_env
    pipe = app.instance.name
    # Make fake_server delay readiness by 2.5s
    c.config.models[0].profile("mtp").env = ["FAKE_DELAY=2.5"]
    c.config.save_profiles()

    # Short timeout -> exit code 2, model keeps loading in background and finishes
    code, out, err = run_cli(qtbot, pipe, home, "start", "mtp", "--timeout", "0.4")
    assert code == 2, (out, err)
    assert "Still starting" in out
    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)

    # --no-wait returns 0 immediately with Starting status for the NEW profile (not the old running one!)
    code, out, err = run_cli(qtbot, pipe, home, "start", "swift-orca", "--no-wait")
    assert code == 0, err
    assert "Starting " in out and "swift-orca" in out and "mtp" not in out
    qtbot.waitUntil(
        lambda: c.manager.status.state is State.RUNNING and c.manager.status.spec.key.name == "swift-orca",
        timeout=10000,
    )

    # restart --no-wait also reports Starting for the restarted profile
    code, out, err = run_cli(qtbot, pipe, home, "restart", "swift-orca", "--no-wait")
    assert code == 0, err
    assert "Starting " in out and "swift-orca" in out
    qtbot.waitUntil(
        lambda: c.manager.status.state is State.RUNNING and c.manager.status.spec.key.name == "swift-orca",
        timeout=10000,
    )


# CLI8
def test_cli_external_port_detection_and_protection(cli_env, qtbot):
    app, c, home, llm, swift = cli_env
    pipe = app.instance.name
    port = c.settings.port

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    try:
        c.manager.check_port(*c.port_target())
        qtbot.waitUntil(lambda: c.manager.status.state is State.EXTERNAL, timeout=5000)

        code, out, err = run_cli(qtbot, pipe, home, "status")
        assert code == 0, err
        assert "Another server is using the port" in out

        code, out, err = run_cli(qtbot, pipe, home, "stop")
        assert code == 1 and "external server" in err

        code, out, err = run_cli(qtbot, pipe, home, "start", "swift-orca")
        assert code == 1 and "already in use" in err
    finally:
        srv.close()


# CLI9
def test_cli_open_and_quit(cli_env, qtbot, monkeypatch):
    app, c, home, llm, swift = cli_env
    pipe = app.instance.name

    assert app.window is None
    code, out, err = run_cli(qtbot, pipe, home, "open")
    assert code == 0, err
    qtbot.waitUntil(lambda: app.window is not None and app.window.isVisible(), timeout=5000)

    quits = []
    monkeypatch.setattr(app, "quit", lambda: quits.append(True))
    code, out, err = run_cli(qtbot, pipe, home, "quit", "--no-wait")
    assert code == 0, err
    qtbot.waitUntil(lambda: quits == [True], timeout=5000)


def test_cli_quit_real_tray_process(tmp_path):
    """Real tray subprocess replies cleanly to `quit` before exiting (no broken-pipe error)."""
    home = tmp_path / "home"
    pipe = f"llama-launcher-quit-test-{uuid.uuid4().hex}"
    cfg = Config(home / "settings.toml", home / "profiles.toml")
    cfg.load()
    cfg.settings.port = free_port()
    cfg.settings.model_folders = [str(tmp_path)]
    cfg.settings.runtimes = [RuntimeEntry("fake", str(FIXTURES))]
    cfg.save_settings()
    cfg.save_profiles()

    env = {**os.environ, "LLAMA_LAUNCHER_HOME": str(home), "LLAMA_LAUNCHER_PIPE": pipe}
    tray = subprocess.Popen(
        [sys.executable, "-m", "llama_launcher"],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        from llama_launcher import ipc

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ipc.is_running(pipe):
            assert tray.poll() is None, f"tray exited early with code {tray.returncode}"
            time.sleep(0.1)
        assert ipc.is_running(pipe), "tray did not start listening in time"

        res = subprocess.run(
            [sys.executable, "-m", "llama_launcher.cli", "quit"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert res.returncode == 0, (res.stdout, res.stderr)
        assert "exited" in res.stdout.lower()
        assert tray.wait(timeout=5) == 0
    finally:
        if tray.poll() is None:
            tray.kill()
            tray.wait(timeout=5)


def test_cli_logs_follow_streams_live(cli_env, qtbot):
    app, c, home, llm, swift = cli_env
    pipe = app.instance.name
    log_file = home / "logs" / "server.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("initial-1\ninitial-2\ninitial-3\n", encoding="utf-8")

    env = {**os.environ, "LLAMA_LAUNCHER_HOME": str(home), "LLAMA_LAUNCHER_PIPE": pipe}
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "llama_launcher.cli", "logs", "-f", "-n", "1"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        assert proc.stdout is not None
        first = proc.stdout.readline()
        assert first.strip() == "initial-3"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write("streamed-live-line\n")
        deadline = time.monotonic() + 5.0
        line = ""
        while time.monotonic() < deadline and not line:
            line = proc.stdout.readline()
        assert line.strip() == "streamed-live-line"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
