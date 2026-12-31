"""Global tab: per-engine defaults every profile of that engine inherits, one sub-tab per engine."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QFormLayout, QPlainTextEdit, QTabWidget, QVBoxLayout, QWidget

from llama_launcher.config import IDLE_MODES
from llama_launcher.engines import ENGINES
from llama_launcher.ui.tabs.base import SettingsTab
from llama_launcher.ui.widgets import (
    WheelComboBox,
    WheelSpinBox,
    choice_combo,
    idle_help,
    info_button,
    select_data,
    with_info,
)

ARGS_PLACEHOLDERS = {
    "llamacpp": "Flags applied to every llama.cpp profile, e.g. --flash-attn on --fit on -t 12",
    "basalt": "Flags applied to every basalt profile, e.g. --max-context 131072 --max-running 2",
    "rustingstrata": "Flags applied to every rustingstrata profile, e.g. --gpu --ctx 131072 --ram-margin 1024",
}


class EngineGlobalPage(QWidget):
    """One engine's global block, built from that engine's declared global_options()."""

    def __init__(self, tab: GlobalTab, engine_id: str):
        super().__init__()
        self.tab = tab
        self.engine_id = engine_id
        self._loading = False
        engine = ENGINES[engine_id]
        f = QFormLayout(self)
        self.choices: dict[str, QComboBox] = {}
        for opt in engine.global_options():
            if opt.kind == "choice" and opt.semantic != "idle_mode":
                combo = choice_combo(opt.choices, blank="(engine default)")
                combo.currentIndexChanged.connect(lambda _, key=opt.key, cb=combo: self._set(key, cb.currentData()))
                f.addRow(opt.label, combo)
                self.choices[opt.key] = combo
        self.idle = WheelComboBox()
        for mode in IDLE_MODES[engine_id]:
            self.idle.addItem(mode, mode)
        self.idle_s = WheelSpinBox(minimum=1, maximum=7 * 1440, suffix=" min")
        self.args = QPlainTextEdit()
        self.args.setPlaceholderText(ARGS_PLACEHOLDERS.get(engine_id, "Flags applied to every profile"))
        self.info = info_button(self, "When idle", idle_help(engine_id))
        f.addRow("When idle", with_info(self.idle, self.info))
        f.addRow("Idle after", self.idle_s)
        f.addRow("Global args", self.args)
        self.idle.currentIndexChanged.connect(lambda _: self._set("idle_mode", self.idle.currentData()))
        self.idle_s.valueChanged.connect(lambda v: self._set("idle_seconds", v * 60))
        self.args.textChanged.connect(lambda: self._set("args", self.args.toPlainText().strip()))
        self.load()

    def _set(self, attr: str, value) -> None:
        if not self._loading and not self.tab.owner.loading:
            self.tab.set_field(self.tab.owner.settings.global_for(self.engine_id), attr, value)

    def load(self) -> None:
        was, self._loading = self._loading, True
        g = self.tab.owner.settings.global_for(self.engine_id)
        for key, combo in self.choices.items():
            select_data(combo, getattr(g, key, ""))
        select_data(self.idle, g.idle_mode)
        self.idle_s.setValue(max(1, round(g.idle_seconds / 60)))
        self.args.setPlainText(g.args)
        self._loading = was


class GlobalTab(SettingsTab):
    title = "Global"

    def __init__(self, owner):
        super().__init__(owner)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        # The settings window's outer tabs already mark the active tab; the nested engine
        # tabs sit on the same background, so give the selected one the highlight colour.
        self.tabs.setStyleSheet(
            """
            QTabWidget::pane { border: 1px solid palette(mid); border-radius: 4px; top: -1px; }
            QTabBar::tab {
                background: palette(mid); color: palette(text);
                padding: 5px 14px; margin-right: 2px;
                border: 1px solid palette(mid); border-bottom: none;
                border-top-left-radius: 4px; border-top-right-radius: 4px;
            }
            QTabBar::tab:hover:!selected { background: palette(light); }
            QTabBar::tab:selected {
                background: palette(highlight); color: palette(highlighted-text);
                border-color: palette(highlight); font-weight: 600;
            }
            """
        )
        self.pages: dict[str, EngineGlobalPage] = {}
        for eid, eng in ENGINES.items():
            page = EngineGlobalPage(self, eid)
            self.pages[eid] = page
            self.tabs.addTab(page, eng.label)
        lay.addWidget(self.tabs)

    def load(self) -> None:
        for page in self.pages.values():
            page.load()
