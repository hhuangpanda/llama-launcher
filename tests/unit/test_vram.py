from dataclasses import replace

from helpers import spec, wait_for

from llama_launcher import cli
from llama_launcher.config import IdleMode
from llama_launcher.controller import status_lines
from llama_launcher.ipc import ActiveProfile, StatusInfo
from llama_launcher.runtimes import VersionInfo
from llama_launcher.server import ServerManager, State, Status
from llama_launcher.vram import format_vram

GIB = 1024**3
MIB = 1024**2


# V1
def test_format_vram():
    assert format_vram(0) == "0 MB"
    assert format_vram(180 * MIB) == "180 MB"
    assert format_vram(512 * MIB) == "512 MB"
    assert format_vram(1 * GIB) == "1.0 GB"
    assert format_vram(int(21.4 * GIB)) == "21.4 GB"


# V1
def test_vram_display_in_tray_and_cli(tmp_path):
    sp = replace(spec(tmp_path), engine="basalt", version=VersionInfo("v0.11.0", None, ""))

    # Running with GPU VRAM -> appended to line 2
    st_run = Status(State.RUNNING, spec=sp, vram_bytes=int(21.4 * GIB))
    assert status_lines(st_run) == (f"Running {sp.title}", "Basalt v0.11.0, 21.4 GB VRAM")

    # Sleeping with 0 VRAM -> still shown
    st_sleep = Status(State.SLEEPING, spec=sp, vram_bytes=0)
    assert status_lines(st_sleep) == (f"Sleeping {sp.title}", "Basalt v0.11.0, 0 MB VRAM")

    # CPU-only running (0 VRAM) -> hidden so line 2 stays uncluttered
    st_cpu = Status(State.RUNNING, spec=sp, vram_bytes=0)
    assert status_lines(st_cpu) == (f"Running {sp.title}", "Basalt v0.11.0")

    # CLI formatting
    prof = ActiveProfile("m/p", "m", "p", "m / p", "m", "basalt", "Basalt", "bs", "v0.11.0")
    out_run = cli._format_status(
        StatusInfo(
            state="running",
            headline="Running m / p",
            active=True,
            port=9931,
            base_url="http://127.0.0.1:9931",
            pid=1234,
            vram_bytes=int(21.4 * GIB),
            profile=prof,
        )
    )
    assert "VRAM:    21.4 GB" in out_run

    out_sleep = cli._format_status(
        StatusInfo(
            state="sleeping",
            headline="Sleeping m / p",
            active=True,
            port=9931,
            base_url="http://127.0.0.1:9931",
            pid=1234,
            vram_bytes=0,
            profile=prof,
        )
    )
    assert "VRAM:    0 MB" in out_sleep

    out_stopped = cli._format_status(StatusInfo(state="stopped", headline="Stopped", port=9931))
    assert "VRAM:" not in out_stopped


# V2
def test_tray_tooltip_keeps_profile_tail_and_port(tmp_path):
    from llama_launcher.ui.tray import TOOLTIP_LIMIT, _utf16_len, format_tooltip

    # Basalt fits completely without truncation once app name and "Running" are compacted
    sp_basalt = replace(
        spec(tmp_path),
        engine="basalt",
        title="Qwen4-35B-A3B-STQ-4.000bpw-24GB / qwen4-35b-a3b-stq-4.000bpw-24gb-basalt",
        version=VersionInfo("v0.11.0", None, ""),
    )
    tip = format_tooltip(Status(State.RUNNING, spec=sp_basalt, vram_bytes=int(14.5 * GIB)), 9931)
    assert _utf16_len(tip) <= TOOLTIP_LIMIT
    assert tip.splitlines() == [
        "🟢 Qwen4-35B-A3B-STQ-4.000bpw-24GB / qwen4-35b-a3b-stq-4.000bpw-24gb-basalt",
        "Basalt v0.11.0, 14.5 GB VRAM",
        "port 9931",
    ]

    # Long llama.cpp title trims from the front so the profile name after '/' and port stay intact
    sp_llama = replace(
        spec(tmp_path),
        engine="llamacpp",
        title="Inkling-2-Mini-GSQ-RCO-IQ3_S / inkling-2-mini-ista-fork-img-cpu",
        version=VersionInfo("b13656", 13656, "bfbbb2a24"),
    )
    tip2 = format_tooltip(
        Status(State.RUNNING, spec=sp_llama, n_ctx=262144, busy=False, vram_bytes=int(14.5 * GIB)),
        9931,
    )
    assert _utf16_len(tip2) <= TOOLTIP_LIMIT
    lines = tip2.splitlines()
    assert lines[0].startswith("🟢 (idle) …") and lines[0].endswith("/ inkling-2-mini-ista-fork-img-cpu")
    assert lines[1] == "256k context, llama.cpp b13656 (bfbbb2a24), 14.5 GB VRAM"
    assert lines[2] == "port 9931"

    # Sleeping uses emoji too
    tip_sleep = format_tooltip(Status(State.SLEEPING, spec=sp_basalt, vram_bytes=0), 9931)
    assert tip_sleep.splitlines()[0].startswith("💤 ") and "0 MB VRAM" in tip_sleep


# V3
def test_vram_sleep_wake_and_peak_reset(tmp_path):
    current_vram = {"val": 20 * GIB}
    mgr = ServerManager(
        tmp_path / "logs",
        tmp_path / "cwd",
        ready_timeout=10,
        poll=0.05,
        idle_poll=0.1,
        vram_reader=lambda pid: current_vram["val"],
    )
    try:
        # Engine without /props (basalt) and idle unload enabled
        sp1 = replace(spec(tmp_path, model_name="big.gguf"), engine="basalt", idle_mode=IdleMode.UNLOAD)
        mgr.start(sp1)
        assert wait_for(lambda: mgr.status.state is State.RUNNING and mgr.status.vram_bytes == 20 * GIB)

        # Drop to 200 MiB (<= 25% of 20 GiB peak) -> SLEEPING
        current_vram["val"] = 200 * MIB
        assert wait_for(lambda: mgr.status.state is State.SLEEPING and mgr.status.vram_bytes == 200 * MIB)

        # Rise to 10 GiB (50% < 75% wake threshold) -> stays SLEEPING
        current_vram["val"] = 10 * GIB
        assert wait_for(lambda: mgr.status.vram_bytes == 10 * GIB)
        assert mgr.status.state is State.SLEEPING

        # Rise to 16 GiB (80% >= 75% wake threshold) -> RUNNING
        current_vram["val"] = 16 * GIB
        assert wait_for(lambda: mgr.status.state is State.RUNNING and mgr.status.vram_bytes == 16 * GIB)

        # Load a smaller second model (4 GiB) -> peak resets to 4 GiB (does NOT stay stuck at 20 GiB!)
        current_vram["val"] = 4 * GIB
        sp2 = replace(spec(tmp_path, model_name="small.gguf"), engine="basalt", idle_mode=IdleMode.UNLOAD)
        mgr.start(sp2)
        assert wait_for(
            lambda: (
                mgr.status.state is State.RUNNING
                and mgr.status.spec is not None
                and mgr.status.spec.key == sp2.key
                and mgr.status.vram_bytes == 4 * GIB
            )
        )
        # Drop to 1.5 GiB (37.5% of 4 GiB > 25%) -> stays RUNNING (would have slept if old 20 GiB peak lingered!)
        current_vram["val"] = int(1.5 * GIB)
        assert wait_for(lambda: mgr.status.vram_bytes == int(1.5 * GIB))
        assert mgr.status.state is State.RUNNING

        # Drop to 500 MiB (<= 25% of 4 GiB) -> SLEEPING
        current_vram["val"] = 500 * MIB
        assert wait_for(lambda: mgr.status.state is State.SLEEPING)
    finally:
        mgr.shutdown()


# V4
def test_vram_under_2gb_peak_never_triggers_sleep(tmp_path):
    current_vram = {"val": 1 * GIB}  # below 2 GiB threshold
    mgr = ServerManager(
        tmp_path / "logs",
        tmp_path / "cwd",
        ready_timeout=10,
        poll=0.05,
        idle_poll=0.1,
        vram_reader=lambda pid: current_vram["val"],
    )
    try:
        sp = replace(spec(tmp_path), engine="basalt", idle_mode=IdleMode.UNLOAD)
        mgr.start(sp)
        assert wait_for(lambda: mgr.status.state is State.RUNNING and mgr.status.vram_bytes == 1 * GIB)

        current_vram["val"] = 0
        assert wait_for(lambda: mgr.status.vram_bytes == 0)
        assert mgr.status.state is State.RUNNING
    finally:
        mgr.shutdown()
