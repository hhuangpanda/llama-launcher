"""Tray-side JSON-RPC dispatcher over InstanceServer."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from llama_launcher.controller import Controller, CtxSource, status_lines
from llama_launcher.engines import get_engine
from llama_launcher.ipc import (
    ActiveProfile,
    ProfileInfo,
    StatusInfo,
    matches_running,
    profile_id,
    resolve_profile,
)
from llama_launcher.launch import ProfileKey, ctx_label, stem
from llama_launcher.server import State, Status
from llama_launcher.single_instance import Responder

log = logging.getLogger("llama_launcher.rpc")


def _ctx_text(n: int, source: CtxSource) -> str:
    if source is CtxSource.MODEL:
        return f"up to {ctx_label(n)}"
    return ctx_label(n) if n else "engine default"


def serialize_status(controller: Controller, st: Status | None = None) -> dict:
    st = st or controller.manager.status
    first, second = status_lines(st)
    spec = st.spec
    profile = None
    if spec is not None and st.state not in (State.STOPPED, State.EXTERNAL):
        profile = ActiveProfile(
            id=f"{stem(spec.key.file)}/{spec.key.name}",
            model=stem(spec.key.file),
            name=spec.key.name,
            title=spec.title,
            alias=spec.alias,
            engine=spec.engine,
            engine_label=get_engine(spec.engine).label,
            runtime=spec.runtime.name if spec.runtime else "",
            version=spec.version.label() if spec.version else "",
        )
    return StatusInfo(
        tray_running=True,
        state=st.state.value,
        headline=first,
        details=second,
        message=st.message,
        active=st.active,
        busy=st.busy,
        idle=st.state is State.SLEEPING or (st.state is State.RUNNING and st.busy is False),
        pid=st.pid,
        port=controller.settings.port,
        base_url=controller.base_url(),
        log_path=st.log_path or str(controller.manager.server_log),
        external_ids=list(st.external_ids),
        n_ctx=st.n_ctx if st.active else None,
        vram_bytes=st.vram_bytes if st.active else None,
        stale=controller.is_stale(),
        profile=profile,
    ).to_dict()


def serialize_profiles(controller: Controller) -> list[dict]:
    running = controller.running_key()
    items: list[dict] = []
    for row in controller.rows():
        model = row.model
        for prof in model.profiles:
            rt, info, problem = controller.runtime(controller.settings, prof)
            ctx_val, ctx_src = controller.start_ctx(model, prof, use_picked=False)
            key = ProfileKey.of(model, prof)
            items.append(
                ProfileInfo(
                    id=profile_id(model, prof),
                    model=stem(model.file),
                    file=model.file,
                    name=prof.name,
                    engine=prof.engine,
                    engine_label=get_engine(prof.engine).label,
                    runtime=rt.name if rt else "",
                    version=info.version.label() if info and info.version else "",
                    runtime_error=problem,
                    ctx=ctx_val,
                    ctx_source=ctx_src.value,
                    ctx_text=_ctx_text(ctx_val, ctx_src),
                    exists=row.exists,
                    implicit=row.implicit,
                    active=running == key,
                ).to_dict()
            )
    return items


class _StartWaiter(QObject):
    """Waits asynchronously on the Qt event loop for a server start generation to finish."""

    def __init__(
        self,
        controller: Controller,
        start_gen: int,
        timeout_s: float,
        responder: Responder,
        on_done: Callable[[_StartWaiter], None],
    ):
        super().__init__()
        self.c = controller
        self.start_gen = start_gen
        self.responder = responder
        self._on_done = on_done
        self._finished = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._timeout)
        self.c.status_changed.connect(self._on_status)
        self.responder.on_cancel(self._cancel)
        self._timer.start(max(1, int(timeout_s * 1000)))
        self._check(self.c.manager.status)

    def _cleanup(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        try:
            self.c.status_changed.disconnect(self._on_status)
        except RuntimeError:
            pass
        self._on_done(self)

    def _finish(self, payload: dict) -> None:
        self._cleanup()
        self.responder.send(payload)

    def _cancel(self) -> None:
        self._cleanup()

    def _timeout(self) -> None:
        self._finish({"ok": True, "timed_out": True, "status": serialize_status(self.c)})

    def _on_status(self, st: Status) -> None:
        self._check(st)

    def _check(self, st: Status) -> None:
        if self._finished:
            return
        if st.gen < self.start_gen:
            return
        if st.gen > self.start_gen:
            self._finish(
                {
                    "ok": False,
                    "error": "start was superseded or cancelled",
                    "status": serialize_status(self.c, st),
                }
            )
            return
        if st.state is State.RUNNING:
            self._finish({"ok": True, "status": serialize_status(self.c, st)})
        elif st.state in (State.FAILED, State.EXTERNAL):
            self._finish(
                {
                    "ok": False,
                    "error": st.message or st.state.value,
                    "status": serialize_status(self.c, st),
                }
            )


class _StopRunner(QObject):
    """Runs Controller.stop() off the UI thread and replies on the main thread when finished."""

    done = Signal()

    def __init__(
        self,
        controller: Controller,
        responder: Responder,
        on_done: Callable[[_StopRunner], None],
    ):
        super().__init__()
        self.c = controller
        self.responder = responder
        self._on_done = on_done
        self.done.connect(self._reply)
        threading.Thread(target=self._run, daemon=True, name="rpc-stop").start()

    def _run(self) -> None:
        try:
            self.c.stop()
        finally:
            self.done.emit()

    def _reply(self) -> None:
        self._on_done(self)
        self.responder.send({"ok": True, "status": serialize_status(self.c)})


class RPCHandler(QObject):
    """Dispatches CLI JSON requests to Controller and App actions."""

    def __init__(
        self,
        controller: Controller,
        open_settings: Callable[[], object],
        quit_app: Callable[[], None],
    ):
        super().__init__()
        self.c = controller
        self.open_settings = open_settings
        self.quit_app = quit_app
        self._active: set[QObject] = set()

    def handle(self, req: dict, responder: Responder) -> None:
        cmd = req.get("cmd")
        if cmd == "ping":
            responder.send({"ok": True})
        elif cmd == "status":
            self.c.reload_if_changed()
            responder.send({"ok": True, "status": serialize_status(self.c)})
        elif cmd == "profiles":
            self.c.reload_if_changed()
            responder.send(
                {
                    "ok": True,
                    "profiles": serialize_profiles(self.c),
                    "status": serialize_status(self.c),
                }
            )
        elif cmd == "start":
            self._handle_start(req, responder)
        elif cmd == "restart":
            self._handle_restart(req, responder)
        elif cmd == "stop":
            self._handle_stop(req, responder)
        elif cmd == "open":
            self.open_settings()
            responder.send({"ok": True})
        elif cmd == "quit":
            responder.send({"ok": True})
            QTimer.singleShot(50, self.quit_app)
        else:
            responder.send({"ok": False, "error": f"unknown command: {cmd!r}"})

    def _parse_launch_args(self, req: dict, responder: Responder) -> tuple[int | None, bool, float] | None:
        ctx = req.get("ctx")
        if ctx is not None and (not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0):
            responder.send({"ok": False, "error": f"invalid context size: {ctx!r}"})
            return None
        wait = bool(req.get("wait", True))
        try:
            timeout = float(req.get("timeout", 15.0))
        except (TypeError, ValueError):
            responder.send({"ok": False, "error": "invalid timeout"})
            return None
        if not math.isfinite(timeout) or (wait and timeout <= 0) or timeout < 0:
            responder.send({"ok": False, "error": "timeout must be a positive finite number"})
            return None
        return ctx, wait, timeout

    def _launch_and_wait(
        self,
        key: ProfileKey,
        ctx: int | None,
        wait: bool,
        timeout: float,
        responder: Responder,
        missing_error: str,
    ) -> None:
        spec = self.c.start(key, ctx_override=ctx)
        if spec is None:
            responder.send({"ok": False, "error": missing_error})
            return
        start_gen = self.c.manager.generation
        if not spec.ok:
            st = self.c.manager.status
            responder.send(
                {"ok": False, "error": st.message or "validation failed", "status": serialize_status(self.c)}
            )
            return
        if not wait:
            starting = Status(
                state=State.STARTING,
                spec=spec,
                message="loading model",
                log_path=str(self.c.manager.server_log),
                gen=start_gen,
            )
            responder.send({"ok": True, "status": serialize_status(self.c, starting)})
            return
        waiter = _StartWaiter(self.c, start_gen, timeout, responder, self._active.discard)
        self._active.add(waiter)

    def _handle_start(self, req: dict, responder: Responder) -> None:
        target = req.get("target")
        if not isinstance(target, str) or not target.strip():
            responder.send({"ok": False, "error": "missing 'target' profile"})
            return
        parsed = self._parse_launch_args(req, responder)
        if parsed is None:
            return
        ctx, wait, timeout = parsed

        self.c.reload_if_changed()
        try:
            row, prof = resolve_profile(self.c.rows(), target)
        except ValueError as e:
            responder.send({"ok": False, "error": str(e)})
            return

        key = ProfileKey.of(row.model, prof)
        st = self.c.manager.status
        if st.active and st.spec is not None and st.spec.key == key:
            if st.state is State.STARTING and wait:
                waiter = _StartWaiter(self.c, st.gen, timeout, responder, self._active.discard)
                self._active.add(waiter)
                return
            responder.send({"ok": True, "already_running": True, "status": serialize_status(self.c, st)})
            return

        self._launch_and_wait(key, ctx, wait, timeout, responder, f"profile not found: {target}")

    def _handle_restart(self, req: dict, responder: Responder) -> None:
        target = req.get("target")
        if target is not None and not isinstance(target, str):
            responder.send({"ok": False, "error": "invalid 'target'"})
            return
        parsed = self._parse_launch_args(req, responder)
        if parsed is None:
            return
        ctx, wait, timeout = parsed

        self.c.reload_if_changed()
        if target and target.strip():
            try:
                row, prof = resolve_profile(self.c.rows(), target)
            except ValueError as e:
                responder.send({"ok": False, "error": str(e)})
                return
            key = ProfileKey.of(row.model, prof)
            missing_err = f"profile not found: {target}"
        else:
            key = self.c.running_key() or self.c.last_key
            if key is None:
                responder.send({"ok": False, "error": "no active or previous profile to restart"})
                return
            missing_err = f"profile no longer exists: {stem(key.file)}/{key.name}"

        self._launch_and_wait(key, ctx, wait, timeout, responder, missing_err)

    def _handle_stop(self, req: dict, responder: Responder) -> None:
        target = req.get("target")
        if target is not None and not isinstance(target, str):
            responder.send({"ok": False, "error": "invalid 'target'"})
            return
        st = self.c.manager.status
        if st.state is State.EXTERNAL:
            responder.send(
                {
                    "ok": False,
                    "error": (
                        f"port {self.c.settings.port} is in use by another program; "
                        "llama-launcher will not stop an external server"
                    ),
                    "status": serialize_status(self.c, st),
                }
            )
            return
        if st.state is State.STOPPED:
            responder.send({"ok": True, "already_stopped": True, "status": serialize_status(self.c, st)})
            return
        if target and st.spec is not None:
            self.c.reload_if_changed()
            if not matches_running(target, self.c.rows(), st.spec.key):
                running_id = f"{stem(st.spec.key.file)}/{st.spec.key.name}"
                responder.send(
                    {
                        "ok": False,
                        "error": f"'{target}' is not running (currently running: {running_id})",
                        "status": serialize_status(self.c, st),
                    }
                )
                return
        runner = _StopRunner(self.c, responder, self._active.discard)
        self._active.add(runner)
