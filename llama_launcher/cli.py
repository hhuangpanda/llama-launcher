"""Command-line interface for llama-launcher (talks to the running tray app over its named pipe)."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from llama_launcher import __version__, catalog, ipc, launch, paths
from llama_launcher.config import Config, ConfigError, Settings
from llama_launcher.engines import get_engine
from llama_launcher.ipc import ProfileInfo, StatusInfo
from llama_launcher.logs import LogTail, prev_path, tail_lines
from llama_launcher.runtimes import Runtime, RuntimeProbe
from llama_launcher.server import external_models, port_in_use
from llama_launcher.vram import display_vram

DEFAULT_START_TIMEOUT = 30.0
TRAY_LAUNCH_TIMEOUT = 10.0
QUIT_WAIT_TIMEOUT = 15.0
DEFAULT_LOG_LINES = 100


def _tray_command() -> list[str]:
    """Command to launch the llama-launcher tray application."""
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).with_name("llama-launcher.exe")
        if exe.is_file():
            return [str(exe)]
    pyw = Path(sys.executable).with_name("pythonw.exe")
    exe = pyw if pyw.is_file() else Path(sys.executable)
    return [str(exe), "-m", "llama_launcher"]


def launch_tray() -> subprocess.Popen:
    """Spawn the tray application detached from this console."""
    cmd = _tray_command()
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        close_fds=True,
    )


def ensure_tray_running(
    *,
    pipe: str | None = None,
    timeout: float = TRAY_LAUNCH_TIMEOUT,
    quiet: bool = False,
) -> bool:
    """Ensure the tray app is running and listening on its pipe. Returns True if it was newly launched."""
    if ipc.is_running(pipe):
        return False
    if not quiet:
        print("Starting llama-launcher...", file=sys.stderr)
    proc = launch_tray()
    deadline = time.monotonic() + timeout
    delay = 0.15
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            proc.wait(timeout=min(delay, remaining))
        except subprocess.TimeoutExpired:
            pass
        if ipc.is_running(pipe):
            return True
        if proc.poll() is not None:
            raise RuntimeError(f"llama-launcher exited before becoming ready (code {proc.returncode})")
        delay = min(delay * 1.5, 0.5)
    raise RuntimeError(f"llama-launcher did not start within {int(timeout)}s")


# ---- offline fallbacks (when tray is not running) ----


def _load_settings_offline() -> Settings:
    cfg = Config(paths.settings_file(), paths.profiles_file())
    try:
        cfg.load()
    except ConfigError as e:
        raise RuntimeError(f"config error: {e}") from e
    return cfg.settings


def _offline_status() -> StatusInfo:
    s = _load_settings_offline()
    connect = launch.connect_host(s.listen)
    base_url = f"http://{connect}:{s.port}"
    log_path = str(paths.logs_dir() / "server.log")
    if port_in_use(s.listen, s.port):
        ids = external_models(connect, s.port, s.api_key)
        return StatusInfo(
            tray_running=False,
            state="external",
            headline="Another server is using the port",
            details=", ".join(os.path.basename(i) for i in ids),
            message=f"port {s.port} is in use by another program",
            port=s.port,
            base_url=base_url,
            log_path=log_path,
            external_ids=ids,
        )
    return StatusInfo(
        tray_running=False,
        state="stopped",
        headline="Stopped",
        port=s.port,
        base_url=base_url,
        log_path=log_path,
    )


def _offline_profiles() -> list[ProfileInfo]:
    cfg = Config(paths.settings_file(), paths.profiles_file())
    try:
        cfg.load()
    except ConfigError as e:
        raise RuntimeError(f"config error: {e}") from e
    cache = catalog.InfoCache(paths.gguf_cache_file())
    entries = catalog.scan(cfg.settings.model_folders, cache)
    probe = RuntimeProbe()
    items: list[ProfileInfo] = []
    for row in launch.model_rows(cfg.models, entries):
        model = row.model
        for prof in model.profiles:
            engine = get_engine(prof.engine)
            rt_name = launch.resolve_runtime_name(cfg.settings, prof)
            rt_entry = cfg.settings.runtime(rt_name)
            version = ""
            problem = ""
            if rt_entry is None:
                problem = f"runtime '{rt_name}' is not defined" if rt_name else "no runtime configured"
            elif rt_entry.engine != prof.engine:
                problem = f"runtime '{rt_name}' is for {rt_entry.engine}, not {prof.engine}"
            else:
                try:
                    info = probe.info(Runtime(rt_entry.name, rt_entry.path, engine=rt_entry.engine))
                    version = info.version.label() if info.version else ""
                except RuntimeError as e:
                    problem = str(e)
            ctx_val, ctx_src = _offline_ctx(cfg.settings, cache, model, prof)
            items.append(
                ProfileInfo(
                    id=ipc.profile_id(model, prof),
                    model=launch.stem(model.file),
                    file=model.file,
                    name=prof.name,
                    engine=prof.engine,
                    engine_label=engine.label,
                    runtime=rt_entry.name if rt_entry else "",
                    version=version,
                    runtime_error=problem,
                    ctx=ctx_val,
                    ctx_source=ctx_src,
                    ctx_text=_format_ctx_text(ctx_val, ctx_src),
                    exists=row.exists,
                    implicit=row.implicit,
                    active=False,
                )
            )
    return items


def _offline_ctx(settings: Settings, cache: catalog.InfoCache, model, prof) -> tuple[int, str]:
    engine = get_engine(prof.engine)
    ctx = getattr(prof.options, engine.context_key, 0)
    if ctx:
        return ctx, "profile"
    g = launch.global_ctx(prof.engine, settings.global_for(prof.engine).args)
    if g:
        return g, "global"
    if engine.default_ctx_from_model:
        try:
            n = cache.get(model.file).context_length or 0
        except Exception:
            n = 0
        if n:
            return n, "model"
    return 0, "none"


def _format_ctx_text(n: int, source: str) -> str:
    if source == "model":
        return f"up to {launch.ctx_label(n)}"
    return launch.ctx_label(n) if n else "engine default"


# ---- formatting ----


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _format_status(st: StatusInfo) -> str:
    lines: list[str] = []
    headline = st.headline or st.state
    lines.append(f"State:   {headline}" + ("" if st.tray_running else " (tray not running)"))
    if st.profile and st.state not in ("stopped", "external"):
        engine_str = " ".join(p for p in (st.profile.engine_label or st.profile.engine, st.profile.version) if p)
        if engine_str:
            lines.append(f"Engine:  {engine_str}")
    if st.n_ctx and st.active:
        lines.append(f"Context: {launch.ctx_label(st.n_ctx)} ({st.n_ctx})")
    vram_text = display_vram(st.vram_bytes, sleeping=st.state == "sleeping") if st.active else None
    if vram_text:
        lines.append(f"VRAM:    {vram_text}")
    if st.port:
        url = st.base_url or f"http://127.0.0.1:{st.port}"
        lines.append(f"URL:     {url}")
    if st.pid:
        lines.append(f"PID:     {st.pid}")
    if st.state == "external" and st.external_ids:
        ids = ", ".join(os.path.basename(i) for i in st.external_ids)
        lines.append(f"Models:  {ids}")
    elif st.state == "failed" and st.message:
        lines.append(f"Error:   {st.message}")
    elif st.state == "stopped" and st.message:
        lines.append(f"Note:    {st.message}")
    if st.stale:
        lines.append("Note:    config changed (restart to apply)")
    return "\n".join(lines)


def _format_profiles(items: list[ProfileInfo]) -> str:
    if not items:
        return "No profiles found. Add a model folder in Settings (run 'llama-launcher-cli open')."
    rows: list[tuple[str, str, str, str]] = []
    for item in items:
        mark = "*" if item.active else ("!" if not item.exists else " ")
        target = item.id + ("" if item.exists else " (missing)")
        if item.runtime_error:
            eng = f"{item.engine_label or item.engine} ({item.runtime_error})"
        else:
            eng = " ".join(p for p in (item.engine_label or item.engine, item.version) if p)
        rows.append((mark, target, eng, item.ctx_text or "engine default"))
    w_id = max(len("PROFILE"), *(len(r[1]) for r in rows))
    w_eng = max(len("ENGINE"), *(len(r[2]) for r in rows))
    out = [f"  {'PROFILE':<{w_id}}  {'ENGINE':<{w_eng}}  CONTEXT"]
    for mark, target, eng, ctx in rows:
        out.append(f"{mark} {target:<{w_id}}  {eng:<{w_eng}}  {ctx}")
    return "\n".join(out)


# ---- command handlers ----


def cmd_profiles(args: argparse.Namespace) -> int:
    try:
        reply = ipc.request({"cmd": "profiles"}, name=args.pipe, timeout=15.0)
        if not reply.get("ok"):
            print(f"Error: {reply.get('error', 'unknown error')}", file=sys.stderr)
            return 1
        items = [ProfileInfo.from_dict(p) for p in reply.get("profiles", [])]
    except ipc.ServerNotRunningError:
        try:
            items = _offline_profiles()
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        _print_json([item.to_dict() for item in items])
    else:
        print(_format_profiles(items))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    try:
        reply = ipc.request({"cmd": "status"}, name=args.pipe, timeout=10.0)
        if not reply.get("ok"):
            print(f"Error: {reply.get('error', 'unknown error')}", file=sys.stderr)
            return 1
        st = StatusInfo.from_dict(reply["status"])
    except ipc.ServerNotRunningError:
        try:
            st = _offline_status()
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        _print_json(st.to_dict())
    else:
        print(_format_status(st))
    return 0


def _parse_launch_flags(args: argparse.Namespace) -> tuple[int | None, bool, float] | None:
    ctx: int | None = None
    if args.ctx is not None:
        try:
            ctx = ipc.parse_ctx(args.ctx)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return None
    wait = not args.no_wait
    timeout = float(args.timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        print(
            "Error: --timeout must be a positive finite number (use --no-wait to return immediately)",
            file=sys.stderr,
        )
        return None
    return ctx, wait, timeout


def _print_launch_reply(reply: dict, args: argparse.Namespace, timeout: float, fallback_target: str) -> int:
    if args.json:
        _print_json(reply)
        if not reply.get("ok"):
            return 1
        return 2 if reply.get("timed_out") else 0

    st = StatusInfo.from_dict(reply["status"]) if isinstance(reply.get("status"), dict) else StatusInfo()
    if not reply.get("ok"):
        print(f"Error: {reply.get('error', 'failed to start')}", file=sys.stderr)
        if st.log_path and st.state == "failed":
            print(f"Server log: {st.log_path}", file=sys.stderr)
        return 1
    if reply.get("timed_out"):
        title = st.profile.title if st.profile else fallback_target
        print(
            f"Still starting {title} after {timeout:g}s (loading in background). "
            "Check 'llama-launcher-cli status' or 'llama-launcher-cli logs -f'."
        )
        return 2
    if reply.get("already_running"):
        if args.ctx is not None:
            print("Already running (use 'llama-launcher-cli restart' to apply a new --ctx).")
        else:
            print("Already running.")
    print(_format_status(st))
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    parsed = _parse_launch_flags(args)
    if parsed is None:
        return 1
    ctx, wait, timeout = parsed

    try:
        ensure_tray_running(pipe=args.pipe, quiet=args.json)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    req = {
        "cmd": "start",
        "target": args.target,
        "ctx": ctx,
        "wait": wait,
        "timeout": timeout,
    }
    ipc_timeout = (timeout + 15.0) if wait else 15.0
    try:
        reply = ipc.request(req, name=args.pipe, timeout=ipc_timeout)
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return _print_launch_reply(reply, args, timeout, args.target)


def cmd_restart(args: argparse.Namespace) -> int:
    parsed = _parse_launch_flags(args)
    if parsed is None:
        return 1
    ctx, wait, timeout = parsed

    if args.target:
        try:
            ensure_tray_running(pipe=args.pipe, quiet=args.json)
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    req = {
        "cmd": "restart",
        "target": args.target,
        "ctx": ctx,
        "wait": wait,
        "timeout": timeout,
    }
    ipc_timeout = (timeout + 15.0) if wait else 15.0
    try:
        reply = ipc.request(req, name=args.pipe, timeout=ipc_timeout)
    except ipc.ServerNotRunningError:
        print(
            "Error: llama-launcher is not running (specify a profile to start it).",
            file=sys.stderr,
        )
        return 1
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return _print_launch_reply(reply, args, timeout, args.target or "current profile")


def cmd_stop(args: argparse.Namespace) -> int:
    try:
        reply = ipc.request({"cmd": "stop", "target": args.target}, name=args.pipe, timeout=30.0)
    except ipc.ServerNotRunningError:
        try:
            st = _offline_status()
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        if args.json:
            _print_json({"ok": st.state != "external", "status": st.to_dict()})
        if st.state == "external":
            if not args.json:
                print(
                    f"Error: llama-launcher is not running, and port {st.port} is in use by another program "
                    "(llama-launcher will not stop an external server).",
                    file=sys.stderr,
                )
            return 1
        if not args.json:
            print("llama-launcher is not running.")
        return 0
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        _print_json(reply)
        return 0 if reply.get("ok") else 1

    if not reply.get("ok"):
        print(f"Error: {reply.get('error', 'failed to stop')}", file=sys.stderr)
        return 1
    if reply.get("already_stopped"):
        print("Already stopped.")
    else:
        print("Stopped.")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    base = paths.logs_dir() / ("app.log" if args.app else "server.log")
    path = prev_path(base) if args.prev else base

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass

    if not args.follow:
        n = DEFAULT_LOG_LINES if args.lines is None else args.lines
        if n < 0:
            print("Error: --lines must be >= 0", file=sys.stderr)
            return 1
        if not path.is_file():
            print(f"No log found at {path}.", file=sys.stderr)
            return 1
        lines = tail_lines(path, n)
        if lines:
            sys.stdout.write("\n".join(lines) + "\n")
            sys.stdout.flush()
        return 0

    if args.lines is not None and args.lines < 0:
        print("Error: --lines must be >= 0", file=sys.stderr)
        return 1

    tail = LogTail(path)
    printed_any = False
    waited_notice = False
    try:
        if args.lines is not None:
            initial = tail.read_tail(args.lines)
            if initial is not None:
                if initial:
                    sys.stdout.write(initial)
                    sys.stdout.flush()
                printed_any = True
            else:
                print(f"Waiting for {path}...", file=sys.stderr)
                waited_notice = True
        while True:
            reset, text = tail.read()
            if reset and printed_any:
                print(f"--- {path.name} rotated ---", file=sys.stderr)
            if text:
                sys.stdout.write(text)
                sys.stdout.flush()
                printed_any = True
            elif not printed_any and not waited_notice and not path.is_file():
                print(f"Waiting for {path}...", file=sys.stderr)
                waited_notice = True
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 0


def cmd_open(args: argparse.Namespace) -> int:
    try:
        reply = ipc.request({"cmd": "open"}, name=args.pipe, timeout=5.0)
        if not reply.get("ok"):
            print(f"Error: {reply.get('error', 'failed to open')}", file=sys.stderr)
            return 1
        print("Opened llama-launcher Settings.")
        return 0
    except ipc.ServerNotRunningError:
        pass
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.no_wait:
        launch_tray()
        print("Started llama-launcher.")
        return 0

    try:
        ensure_tray_running(pipe=args.pipe, quiet=True)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print("Started llama-launcher.")
    return 0


def cmd_quit(args: argparse.Namespace) -> int:
    try:
        reply = ipc.request({"cmd": "quit"}, name=args.pipe, timeout=5.0)
        if not reply.get("ok"):
            print(f"Error: {reply.get('error', 'failed to quit')}", file=sys.stderr)
            return 1
    except ipc.ServerNotRunningError:
        print("llama-launcher is not running.")
        return 0
    except ipc.IPCError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.no_wait:
        print("Quit requested.")
        return 0

    deadline = time.monotonic() + QUIT_WAIT_TIMEOUT
    while time.monotonic() < deadline:
        if not ipc.is_running(args.pipe):
            print("llama-launcher exited.")
            return 0
        time.sleep(0.2)
    print(
        "Quit requested, but llama-launcher is still running (Settings may be prompting about unsaved changes).",
        file=sys.stderr,
    )
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llama-launcher-cli",
        description="Control and inspect llama-launcher from the terminal.",
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--pipe", default=None, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)

    sp_profiles = sub.add_parser("profiles", help="List available model profiles.")
    sp_profiles.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    sp_profiles.set_defaults(func=cmd_profiles)

    sp_status = sub.add_parser("status", help="Show the current server state.")
    sp_status.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    sp_status.set_defaults(func=cmd_status)

    def _add_launch_options(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--ctx",
            default=None,
            help="One-shot context size override for this launch (e.g. 32768 or 32k).",
        )
        sp.add_argument(
            "--no-wait",
            action="store_true",
            help="Return immediately after starting instead of waiting for the server to become ready.",
        )
        sp.add_argument(
            "--timeout",
            type=float,
            default=DEFAULT_START_TIMEOUT,
            help=f"Seconds to wait for the server to become ready (default: {int(DEFAULT_START_TIMEOUT)}).",
        )
        sp.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    sp_start = sub.add_parser(
        "start",
        help="Start a profile (no-op if already running; launches llama-launcher first if not running).",
    )
    sp_start.add_argument("target", help="Profile to start (<model>, <model>/<profile>, or unique profile name).")
    _add_launch_options(sp_start)
    sp_start.set_defaults(func=cmd_start)

    sp_restart = sub.add_parser(
        "restart",
        help="Restart the running (or specified) profile, applying any config changes.",
    )
    sp_restart.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional profile to restart (defaults to the currently running or last started profile).",
    )
    _add_launch_options(sp_restart)
    sp_restart.set_defaults(func=cmd_restart)

    sp_stop = sub.add_parser("stop", help="Stop the currently running profile.")
    sp_stop.add_argument("target", nargs="?", default=None, help="Optional profile to verify before stopping.")
    sp_stop.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    sp_stop.set_defaults(func=cmd_stop)

    sp_logs = sub.add_parser("logs", help="Show or stream the server log (or app log with --app).")
    sp_logs.add_argument(
        "-n",
        "--lines",
        type=int,
        default=None,
        help=(
            f"Show the last N lines (default: {DEFAULT_LOG_LINES}; "
            "with -f, streams up to 256 KiB of recent output first unless -n is set)."
        ),
    )
    sp_logs.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Stream new log lines continuously (shows up to 256 KiB of recent output first unless -n is set).",
    )
    sp_logs.add_argument("--prev", action="store_true", help="Read the previous rotated log (*.prev.log).")
    sp_logs.add_argument("--app", action="store_true", help="Read app.log instead of server.log.")
    sp_logs.set_defaults(func=cmd_logs)

    sp_open = sub.add_parser(
        "open",
        help="Open llama-launcher (starts the tray app, or opens Settings if already running).",
    )
    sp_open.add_argument("--no-wait", action="store_true", help="Do not wait for startup when launching.")
    sp_open.set_defaults(func=cmd_open)

    sp_quit = sub.add_parser("quit", help="Quit the running llama-launcher tray app (stops any running model).")
    sp_quit.add_argument("--no-wait", action="store_true", help="Do not wait for the app to finish exiting.")
    sp_quit.set_defaults(func=cmd_quit)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
