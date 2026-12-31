"""Small shared widgets."""

from __future__ import annotations

import ipaddress

from PySide6.QtCore import QPoint, QRect, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QAbstractSocket, QNetworkInterface
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QSpinBox, QToolButton, QToolTip, QWidget

IDLE_HELP = (
    "<b>sleep</b>: after the idle time, llama-server unloads the model and frees the VRAM but keeps running. "
    "The next request reloads it automatically (a few seconds).<br><br>"
    "<b>stop</b>: after the idle time, the server process is ended. Start it again from the tray.<br><br>"
    "<b>off</b>: the model stays loaded until you stop it."
)
UNLOAD_HELP = (
    "<b>unload</b>: after the idle time, the engine unloads the model and frees its memory but keeps running. "
    "The next request reloads it automatically.<br><br>"
    "<b>off</b>: the model stays loaded until you stop it."
)


def idle_help(engine: str) -> str:
    return IDLE_HELP if engine == "llamacpp" else UNLOAD_HELP


_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def open_path(path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class WheelComboBox(QComboBox):
    """A combo box that ignores wheel changes unless its popup is open."""

    def wheelEvent(self, event) -> None:
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class WheelSpinBox(QSpinBox):
    """A spin box that never changes from the mouse wheel; type or use the arrows instead."""

    def wheelEvent(self, event) -> None:
        event.ignore()


def choice_combo(choices, blank: str | None = None) -> QComboBox:
    """Each item's data is its text; `blank` adds a first item whose data is ""."""
    combo = WheelComboBox()
    if blank is not None:
        combo.addItem(blank, "")
    for v in choices:
        combo.addItem(v, v)
    return combo


def select_data(combo: QComboBox, value) -> None:
    """Select the item holding value, else the first item."""
    combo.setCurrentIndex(max(0, combo.findData(value)))


def tailscale_ipv4() -> list[str]:
    """IPv4 addresses Tailscale has assigned to this PC (empty when it isn't connected)."""
    out = []
    for iface in QNetworkInterface.allInterfaces():
        if not iface.flags() & QNetworkInterface.IsUp:
            continue
        for entry in iface.addressEntries():
            ip = entry.ip()
            if ip.protocol() == QAbstractSocket.IPv4Protocol and ipaddress.ip_address(ip.toString()) in _CGNAT:
                out.append(ip.toString())
    return out


def info_button(parent: QWidget, title: str, html: str) -> QToolButton:
    """'?' that shows its help as a tooltip on hover and on click; nothing to dismiss."""
    b = QToolButton(parent)
    b.setText("?")
    tip = f"<div style='width:420px'>{html}</div>"
    b.setToolTip(tip)
    b.clicked.connect(lambda: QToolTip.showText(b.mapToGlobal(QPoint(0, b.height())), b.toolTip(), b, QRect(), 30000))
    return b


def with_info(widget: QWidget, button: QToolButton) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(widget, 1)
    lay.addWidget(button)
    return w


class InheritSpin(QWidget):
    """A spin box with an 'inherit' toggle; value() is 0 while inheriting.
    `scale` converts between the shown unit and the stored one (60: minutes shown, seconds stored)."""

    changed = Signal(int)

    def __init__(self, minimum=1, maximum=10_000_000, step=1, suffix="", scale=1, empty_text: str = ""):
        super().__init__()
        self.scale = scale
        self._empty_text = empty_text
        self._inherited_hint = 0
        self.inherit = QCheckBox("inherit")
        self.spin = WheelSpinBox(minimum=minimum, maximum=maximum, singleStep=step, suffix=suffix)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.inherit)
        lay.addWidget(self.spin, 1)
        self.note = QLabel()
        self.note.setStyleSheet("color: gray;")
        lay.addWidget(self.note)
        self.inherit.toggled.connect(self._toggled)
        self.spin.valueChanged.connect(lambda _: self.changed.emit(self.value()))

    def _apply_display(self, inheriting: bool, shown: int) -> None:
        if inheriting and not shown and self._empty_text:
            self.spin.setSpecialValueText(self._empty_text)
            self.spin.setValue(self.spin.minimum())
        else:
            self.spin.setSpecialValueText("")
            if shown:
                self.spin.setValue(max(self.spin.minimum(), round(shown / self.scale)))

    def _toggled(self, on: bool) -> None:
        self.spin.setEnabled(not on)
        self.note.setVisible(on and bool(self.note.text()))
        self.spin.blockSignals(True)
        self._apply_display(on, self._inherited_hint if on else 0)
        self.spin.blockSignals(False)
        self.changed.emit(self.value())

    def value(self) -> int:
        return 0 if self.inherit.isChecked() else self.spin.value() * self.scale

    def set_value(self, stored: int, inherited_hint: int = 0, note: str = "") -> None:
        """stored 0 means inherit; the disabled box then shows inherited_hint (stored units) and note."""
        self._inherited_hint = inherited_hint
        self.note.setText(note)
        self.note.setVisible(stored == 0 and bool(note))
        self.blockSignals(True)
        self.spin.blockSignals(True)
        shown = stored or inherited_hint
        if stored == 0 and not inherited_hint and self._empty_text:
            self.spin.setSpecialValueText(self._empty_text)
            self.spin.setValue(self.spin.minimum())
        else:
            self.spin.setSpecialValueText("")
            self.spin.setValue(max(self.spin.minimum(), round(shown / self.scale)) if shown else self.spin.minimum())
        self.inherit.setChecked(stored == 0)
        self.spin.setEnabled(stored != 0)
        self.spin.blockSignals(False)
        self.blockSignals(False)
