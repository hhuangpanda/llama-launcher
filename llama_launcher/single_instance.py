"""One app instance per user; a second launch asks the first to open Settings (or to quit)."""

from __future__ import annotations

import getpass
import json
import os
from collections.abc import Callable

import shiboken6
from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

SHOW_SETTINGS = b"show-settings"
QUIT = b"quit"


def server_name() -> str:
    return os.environ.get("LLAMA_LAUNCHER_PIPE") or f"llama-launcher-{getpass.getuser()}"


def notify_existing(name: str | None = None, message: bytes = SHOW_SETTINGS, timeout_ms: int = 2000) -> bool:
    """True when another instance is listening (this one should exit). Sends message to it."""
    sock = QLocalSocket()
    sock.connectToServer(name or server_name())
    if not sock.waitForConnected(500):
        return False
    sock.write(message)
    sock.flush()
    sock.waitForBytesWritten(500)
    # Hanging up right away can lose the message if the instance hasn't accepted the connection yet;
    # it hangs up itself once it has read it.
    sock.waitForDisconnected(timeout_ms)
    return True


class Responder:
    """Sends one JSON response back over a connected QLocalSocket and tracks client disconnect."""

    def __init__(self, sock: QLocalSocket):
        self._sock = sock
        self._sent = False
        self._on_cancel: list[Callable[[], None]] = []
        sock.disconnected.connect(self._disconnected)

    @property
    def done(self) -> bool:
        return self._sent

    def on_cancel(self, cb: Callable[[], None]) -> None:
        if self._sent:
            cb()
        else:
            self._on_cancel.append(cb)

    def _disconnected(self) -> None:
        if not self._sent:
            self._sent = True
            for cb in self._on_cancel:
                cb()
            self._on_cancel.clear()

    def send(self, payload: dict) -> None:
        if self._sent:
            return
        self._sent = True
        self._on_cancel.clear()
        if shiboken6.isValid(self._sock) and self._sock.state() == QLocalSocket.ConnectedState:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self._sock.write(raw)
            self._sock.flush()
            self._sock.waitForBytesWritten(500)
            self._sock.disconnectFromServer()


class InstanceServer(QObject):
    message = Signal(str)

    def __init__(
        self,
        name: str | None = None,
        handler: Callable[[dict, Responder], None] | None = None,
    ):
        super().__init__()
        self.name = name or server_name()
        self.handler = handler
        self._buffers: dict[QLocalSocket, bytearray] = {}
        self.server = QLocalServer(self)
        QLocalServer.removeServer(self.name)  # stale socket from a crashed instance
        if not self.server.listen(self.name):
            raise RuntimeError(f"can't listen on {self.name}: {self.server.errorString()}")
        self.server.newConnection.connect(self._accept)

    def _accept(self) -> None:
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            self._buffers[sock] = bytearray()
            sock.readyRead.connect(lambda s=sock: self._read(s))
            sock.disconnected.connect(lambda s=sock: self._cleanup(s))
            if sock.bytesAvailable():  # arrived before the connection was accepted: no readyRead for it
                self._read(sock)

    def _cleanup(self, sock: QLocalSocket) -> None:
        self._buffers.pop(sock, None)
        if shiboken6.isValid(sock):
            sock.deleteLater()

    def _read(self, sock: QLocalSocket) -> None:
        buf = self._buffers.get(sock)
        if buf is None:
            return
        buf.extend(bytes(sock.readAll()))
        if not buf:
            return
        if not buf.startswith(b"{"):
            # Legacy fire-and-forget string command (show-settings, quit).
            data = bytes(buf).decode(errors="replace")
            self._buffers.pop(sock, None)
            sock.disconnectFromServer()  # tells the sender it arrived
            self.message.emit(data)
            return
        nl = buf.find(b"\n")
        if nl < 0:
            return
        line = bytes(buf[:nl])
        self._buffers.pop(sock, None)
        responder = Responder(sock)
        try:
            req = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            responder.send({"ok": False, "error": f"invalid request: {e}"})
            return
        if not isinstance(req, dict):
            responder.send({"ok": False, "error": "invalid request: expected JSON object"})
            return
        if self.handler is None:
            responder.send({"ok": False, "error": "RPC handler not configured"})
            return
        try:
            self.handler(req, responder)
        except Exception as e:
            responder.send({"ok": False, "error": str(e)})
