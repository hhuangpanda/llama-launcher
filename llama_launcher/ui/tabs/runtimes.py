"""Runtimes tab: engine build folders and one default runtime per engine."""

from __future__ import annotations

import os

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from llama_launcher.config import RuntimeEntry
from llama_launcher.engines import ENGINES, get_engine
from llama_launcher.runtimes import Runtime
from llama_launcher.ui.icons import emoji_icon
from llama_launcher.ui.tabs.base import SettingsTab
from llama_launcher.ui.widgets import WheelComboBox, select_data


class RuntimesTab(SettingsTab):
    title = "Runtimes"

    def __init__(self, owner):
        super().__init__(owner)
        lay = QVBoxLayout(self)
        lay.addWidget(
            QLabel("Folders that contain an engine executable (llama-server.exe, basalt.exe, rustingstrata).")
        )
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "Engine", "Folder", "Version"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(3, round(header.defaultSectionSize() * 1.25))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(110)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        add = QPushButton("Add folder...")
        add.clicked.connect(self._add)
        rm = QPushButton("Remove")
        rm.clicked.connect(self._remove)
        row.addWidget(add)
        row.addWidget(rm)
        row.addStretch()
        lay.addLayout(row)
        defaults_box = QFormLayout()
        self.defaults: dict[str, QComboBox] = {}
        for eid, eng in ENGINES.items():
            combo = WheelComboBox()
            combo.currentIndexChanged.connect(lambda _, e=eid, c=combo: self._set_default(e, c.currentData() or ""))
            self.defaults[eid] = combo
            defaults_box.addRow(f"Default {eng.label} runtime", combo)
        lay.addLayout(defaults_box)

    def _set_default(self, engine: str, name: str) -> None:
        if self.owner.loading:
            return
        if name:
            self.owner.settings.default_runtimes[engine] = name
        else:
            self.owner.settings.default_runtimes.pop(engine, None)
        self.owner.changed()

    def load(self) -> None:
        s = self.owner.settings
        was, self.owner.loading = self.owner.loading, True
        self.table.setRowCount(0)
        for r in s.runtimes:
            i = self.table.rowCount()
            self.table.insertRow(i)
            rt = self.c.runtime_factory(r)
            try:
                version = self.c.probe.info(rt).version.label()
            except RuntimeError as e:
                version = f"problem: {e}"
            engine = get_engine(r.engine)
            for col, text in enumerate((r.name, engine.label, r.path, version)):
                item = QTableWidgetItem(text)
                if col == 1 and engine.emoji:
                    item.setIcon(emoji_icon(engine.emoji))
                self.table.setItem(i, col, item)
        for eid, combo in self.defaults.items():
            combo.clear()
            combo.addItem("(first in list)", "")
            for r in s.runtimes_for(eid):
                combo.addItem(r.name, r.name)
            select_data(combo, s.default_runtimes.get(eid, ""))
        self.owner.loading = was

    def _add(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder with an engine executable")
        if not folder:
            return
        folder = os.path.normpath(folder)
        matches = [eng for eng in ENGINES.values() if eng.find_exe(folder)]
        if not matches:
            hints = "; ".join(f"{eng.label}: {eng.exe_hint()}" for eng in ENGINES.values())
            QMessageBox.warning(self, "No engine found", f"Not an engine folder ({hints}).")
            return
        if len(matches) == 1:
            engine = matches[0]
        else:
            labels = [eng.label for eng in matches]
            label, ok = QInputDialog.getItem(self, "Engine", "Which engine is this folder for?", labels, 0, False)
            if not ok:
                return
            engine = next(e for e in matches if e.label == label)
        problem = Runtime("new", folder, engine=engine.id).check()
        if problem:
            QMessageBox.warning(self, f"Not a {engine.label} folder", problem)
            return
        name, ok = QInputDialog.getText(
            self,
            "Runtime name",
            f"Name for this {engine.label} build:",
            text=os.path.basename(folder.rstrip("\\")) or engine.id,
        )
        name = name.strip()
        if not ok or not name:
            return
        if self.owner.settings.runtime(name):
            QMessageBox.warning(self, "Name taken", f"A runtime called '{name}' already exists.")
            return
        self.owner.settings.runtimes.append(RuntimeEntry(name, folder, engine.id))
        self.load()
        self.owner.changed()

    def _remove(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        s = self.owner.settings
        removed = s.runtimes.pop(row)
        if s.default_runtimes.get(removed.engine) == removed.name:
            s.default_runtimes.pop(removed.engine, None)
        self.load()
        self.owner.changed()
