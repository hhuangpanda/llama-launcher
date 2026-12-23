"""Editor for one model's shared fields and one of its profiles, with a live command preview."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from llama_launcher import catalog, paths
from llama_launcher.args import ArgError, drop_flag, flag_value, format_argv, tokenize
from llama_launcher.config import (
    BASALT_KV_TYPES,
    CACHE_TYPES,
    IDLE_MODES,
    STRATA_KV_TYPES,
    ModelEntry,
    Profile,
    Settings,
)
from llama_launcher.engines import ENGINES, get_engine
from llama_launcher.launch import LaunchSpec, Level, global_ctx, stem
from llama_launcher.runtimes import HelpTable
from llama_launcher.server_flags import DFLASH_FAMILY, DRAFT_DFLASH, NGRAM_TYPES, SPEC_AUTO, SPEC_TYPE
from llama_launcher.ui.widgets import (
    IDLE_HELP,
    UNLOAD_HELP,
    InheritSpin,
    WheelComboBox,
    choice_combo,
    info_button,
    with_info,
)

INHERIT = "(inherit)"
NONE = "(none)"
OFF = "off"
SPEC_HELP = (
    "Sets <b>--spec-type</b>. <b>Draft</b> offers only the type the model's draft file needs "
    "(or built-in MTP); <b>Auto</b> passes no --spec-type so llama-server reads it from the draft. "
    "To turn a draft off, set Draft file to (none). "
    "<b>N-gram</b> needs no draft. Choosing either replaces a --spec-type in this profile's args; "
    "Auto also drops one from global args."
)
KV_CHOICES = {"basalt": BASALT_KV_TYPES, "rustingstrata": STRATA_KV_TYPES}


class SidecarPicker(QWidget):
    changed = Signal(str)

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.combo = WheelComboBox()
        self.combo.setEditable(False)
        self.combo.setMinimumContentsLength(40)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.combo, 1)
        lay.addWidget(browse)
        self.combo.currentIndexChanged.connect(lambda _: self.changed.emit(self.value()))

    def set_options(self, current: str, compatible: list[str]) -> None:
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem(NONE, "")
        for p in compatible:
            self.combo.addItem(f"{os.path.basename(p)}   ({os.path.dirname(p)})", p)
        if current and paths.norm(current) not in {paths.norm(p) for p in compatible}:
            self.combo.addItem(f"{os.path.basename(current)}   (not a match for this model)", current)
        idx = max(
            0,
            next(
                (
                    i
                    for i in range(self.combo.count())
                    if self.combo.itemData(i) and paths.norm(self.combo.itemData(i)) == paths.norm(current)
                ),
                0,
            ),
        )
        self.combo.setCurrentIndex(idx if current else 0)
        self.combo.blockSignals(False)

    def value(self) -> str:
        return self.combo.currentData() or ""

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Pick {self.kind}", "", "GGUF (*.gguf)")
        if path:
            path = os.path.normpath(path)
            self.combo.addItem(os.path.basename(path), path)
            self.combo.setCurrentIndex(self.combo.count() - 1)


class ProfileEditor(QWidget):
    edited = Signal()  # any field changed; the owner refreshes the preview

    def __init__(self):
        super().__init__()
        self.model: ModelEntry | None = None
        self.profile: Profile | None = None
        self._settings: Settings | None = None
        self._entries: list[catalog.FileEntry] = []
        self._entry: catalog.FileEntry | None = None
        self._sug: catalog.Suggestion | None = None
        self._dtype: str | None = None
        self._loading = False
        self._rows: list[tuple[QWidget, tuple[str, ...]]] = []

        model_box = QGroupBox("Model")
        mf = self._model_form = QFormLayout(model_box)
        self.file_label = QLabel()
        self.file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mf.addRow("File", self.file_label)

        prof_box = QGroupBox("Profile")
        pf = self._profile_form = QFormLayout(prof_box)
        self.name = QLineEdit()
        self.alias = QLineEdit()
        self.engine = WheelComboBox()
        for eid, eng in ENGINES.items():
            self.engine.addItem(eng.label, eid)
        self.runtime = WheelComboBox()
        self.lora = SidecarPicker("LoRA adapter")
        self.ctx = InheritSpin(minimum=256, maximum=4_194_304, step=1024, suffix=" tokens")
        self.ctk = choice_combo(CACHE_TYPES, blank=INHERIT)
        self.ctv = choice_combo(CACHE_TYPES, blank=INHERIT)
        kv_box = self._kv_box = QWidget()
        kl = QHBoxLayout(kv_box)
        kl.setContentsMargins(0, 0, 0, 0)
        kl.addWidget(QLabel("K"))
        kl.addWidget(self.ctk, 1)
        kl.addWidget(QLabel("V"))
        kl.addWidget(self.ctv, 1)
        self.kv = WheelComboBox()
        self.slots = InheritSpin(minimum=1, maximum=1024)
        self.threads = InheritSpin(minimum=1, maximum=1024)
        self.idle_mode = WheelComboBox()
        self.idle_seconds = InheritSpin(minimum=1, maximum=7 * 1440, suffix=" min", scale=60)
        self.idle_info = info_button(self, "When idle", IDLE_HELP)
        name_alias = self._name_alias_row = QWidget()
        nl = QHBoxLayout(name_alias)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.addWidget(QLabel("Name"))
        nl.addWidget(self.name, 1)
        nl.addSpacing(8)
        nl.addWidget(QLabel("Alias (model id)"))
        nl.addWidget(self.alias, 1)
        engine_runtime = self._engine_runtime_row = QWidget()
        el = QHBoxLayout(engine_runtime)
        el.setContentsMargins(0, 0, 0, 0)
        el.addWidget(QLabel("Engine"))
        el.addWidget(self.engine, 1)
        el.addSpacing(8)
        el.addWidget(QLabel("Runtime"))
        el.addWidget(self.runtime, 1)
        idle_wrap = self._idle_wrap = QWidget()
        il = QHBoxLayout(idle_wrap)
        il.setContentsMargins(0, 0, 0, 0)
        il.addWidget(self.idle_mode, 1)
        il.addWidget(self.idle_info)
        il.addSpacing(8)
        il.addWidget(QLabel("Idle after"))
        il.addWidget(self.idle_seconds, 1)
        self.mmproj = SidecarPicker("mmproj")
        self.draft = SidecarPicker("draft model")
        self.mtp_hint = QLabel()
        self.spec_draft = WheelComboBox()
        self.spec_ngram = choice_combo(NGRAM_TYPES, blank="Off")
        self.spec_hint = QLabel(wordWrap=True)
        spec = self._spec_widget = QWidget()
        sl = QHBoxLayout(spec)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Draft"))
        sl.addWidget(self.spec_draft, 1)
        sl.addWidget(QLabel("N-gram"))
        sl.addWidget(self.spec_ngram, 1)
        self.spec_info = info_button(self, "Speculative decoding", SPEC_HELP)
        spec_wrap = with_info(spec, self.spec_info)
        self.args = QPlainTextEdit()
        self.args.setPlaceholderText("Extra engine flags for this profile; they override the engine's global args.")
        self.args.setFixedHeight(80)
        self.unset = QLineEdit()
        self.unset.setPlaceholderText("Global flags to remove, e.g. --spec-type --spec-draft-n-max")
        self.env = QLineEdit()
        self.env.setPlaceholderText("Environment overrides, e.g. STRATA_NO_UPDATE_CHECK=1")
        pf.addRow(name_alias)
        pf.addRow(engine_runtime)
        pf.addRow("LoRA", self.lora)
        pf.addRow("Context size", self.ctx)
        pf.addRow("KV cache", self._kv_box)
        pf.addRow("KV cache", self.kv)
        pf.addRow("Parallel slots", self.slots)
        pf.addRow(idle_wrap)
        pf.addRow("mmproj", self.mmproj)
        pf.addRow("Draft file", self.draft)
        pf.addRow("", self.mtp_hint)
        pf.addRow("Speculative", spec_wrap)
        pf.addRow("", self.spec_hint)
        pf.addRow("CPU threads", self.threads)
        pf.addRow("Args", self.args)
        pf.addRow("Unset", self.unset)
        pf.addRow("Env", self.env)
        self._rows = [
            (self.lora, ("llamacpp",)),
            (self.ctx, ("llamacpp", "basalt", "rustingstrata")),
            (self._kv_box, ("llamacpp",)),
            (self.kv, ("basalt", "rustingstrata")),
            (self.slots, ("llamacpp", "basalt", "rustingstrata")),
            (idle_wrap, ("llamacpp", "basalt", "rustingstrata")),
            (self.mmproj, ("llamacpp", "rustingstrata")),
            (self.draft, ("llamacpp",)),
            (self.mtp_hint, ("llamacpp",)),
            (spec_wrap, ("llamacpp",)),
            (self.spec_hint, ("llamacpp",)),
            (self.threads, ("rustingstrata",)),
        ]

        self.preview = QPlainTextEdit(readOnly=True)
        self.preview.setFont(QFont("Consolas", 9))
        self.preview.setObjectName("preview")
        self.preview.setMinimumHeight(self.preview.fontMetrics().lineSpacing() * 7 + 12)
        self.problems = QLabel(wordWrap=True)
        self.problems.setObjectName("problems")

        lay = QVBoxLayout(self)
        lay.addWidget(model_box)
        lay.addWidget(prof_box)
        lay.addWidget(self.problems)
        lay.addWidget(QLabel("Command line"))
        lay.addWidget(self.preview, 1)

        self.mmproj.changed.connect(lambda v: self._set_opt("mmproj", v))
        self.draft.changed.connect(self._draft_changed)
        self.spec_draft.currentIndexChanged.connect(lambda _: self._spec_edited())
        self.spec_ngram.currentIndexChanged.connect(lambda _: self._spec_edited())
        self.lora.changed.connect(lambda v: self._set_opt("lora", v))
        self.name.textChanged.connect(lambda v: self._set("name", v.strip()))
        self.alias.textChanged.connect(lambda v: self._set("alias", v.strip()))
        self.engine.currentIndexChanged.connect(lambda _: self._engine_changed())
        self.runtime.currentIndexChanged.connect(lambda _: self._set("runtime", self.runtime.currentData() or ""))
        self.ctx.changed.connect(lambda v: self._set_opt(self._ctx_key(), v))
        self.ctk.currentIndexChanged.connect(lambda _: self._set_opt("cache_type_k", self.ctk.currentData()))
        self.ctv.currentIndexChanged.connect(lambda _: self._set_opt("cache_type_v", self.ctv.currentData()))
        self.kv.currentIndexChanged.connect(lambda _: self._set_opt("kv", self.kv.currentData()))
        self.slots.changed.connect(lambda v: self._set_opt("slots", v))
        self.threads.changed.connect(lambda v: self._set_opt("threads", v))
        self.idle_mode.currentIndexChanged.connect(lambda _: self._set_opt("idle_mode", self.idle_mode.currentData()))
        self.idle_seconds.changed.connect(lambda v: self._set_opt("idle_seconds", v))
        self.args.textChanged.connect(self._args_changed)
        self.unset.textChanged.connect(self._unset_changed)
        self.env.textChanged.connect(self._env_changed)
        self.setEnabled(False)

    # ---- loading ----
    def _engine_id(self) -> str:
        return self.profile.engine if self.profile else "llamacpp"

    def _ctx_key(self) -> str:
        return get_engine(self._engine_id()).context_key

    def load(self, model: ModelEntry, profile: Profile, settings: Settings, entries: list[catalog.FileEntry]) -> None:
        self._loading = True
        self.model, self.profile = model, profile
        self._settings, self._entries = settings, entries
        self.file_label.setText(model.file)
        entry = next(
            (e for e in entries if e.kind is catalog.Kind.MODEL and paths.norm(e.path) == paths.norm(model.file)), None
        )
        self._entry = entry
        self._sug = catalog.suggest(entry, entries) if entry and entry.info else None
        self.mtp_hint.setText(
            "Built-in MTP head: draft-mtp works without a draft file." if self._sug and self._sug.builtin_mtp else ""
        )
        self._profile_form.setRowVisible(self.mtp_hint, bool(self.mtp_hint.text()))
        self.name.setText(profile.name)
        self.alias.setText(profile.alias)
        self.alias.setPlaceholderText(stem(model.file))
        idx = self.engine.findData(profile.engine)
        if idx < 0:
            self.engine.addItem(profile.engine, profile.engine)
            idx = self.engine.count() - 1
        self.engine.setCurrentIndex(idx)
        self._load_active_views()
        self._refresh_spec()
        self.setEnabled(True)
        self._loading = False

    def _load_active_views(self) -> None:
        """Refresh runtime choices and every engine-specific widget from the profile's active engine."""
        assert self.profile is not None and self._settings is not None
        engine_id = self.profile.engine
        engine = get_engine(engine_id)
        opts, g = self.profile.options, self._settings.global_for(engine_id)
        for widget, engines in self._rows:
            visible = engine_id in engines
            if widget is self.mtp_hint:
                visible = visible and bool(self.mtp_hint.text())
            elif widget is self.spec_hint:
                visible = False  # _refresh_spec shows it when there is a hint
            self._profile_form.setRowVisible(widget, visible)
        self.idle_info.setToolTip(
            f"<div style='width:420px'>{IDLE_HELP if engine_id == 'llamacpp' else UNLOAD_HELP}</div>"
        )
        # runtime combo is scoped to the engine
        self.runtime.blockSignals(True)
        self.runtime.clear()
        rts = self._settings.runtimes_for(engine_id)
        default_rt = self._settings.default_runtimes.get(engine_id) or (rts[0].name if rts else "none")
        self.runtime.addItem(f"(default: {default_rt})", "")
        for r in rts:
            self.runtime.addItem(r.name, r.name)
        self._select(self.runtime, self.profile.runtime)
        self.runtime.blockSignals(False)
        # context
        glob_ctx = global_ctx(engine_id, g.args)
        model_ctx = self._entry.info.context_length if self._entry and self._entry.info else 0
        ctx_hint = (
            "model's trained context; --fit (on by default) lowers it to fit VRAM"
            if engine_id == "llamacpp"
            else "model's trained context"
        )
        ctx_val = getattr(opts, engine.context_key)
        if glob_ctx:
            self.ctx.set_value(ctx_val, glob_ctx, "from global args")
        else:
            self.ctx.set_value(ctx_val, model_ctx or 0, ctx_hint)
        self._select(self.ctk, self.profile.llamacpp.cache_type_k)
        self._select(self.ctv, self.profile.llamacpp.cache_type_v)
        self.kv.blockSignals(True)
        self.kv.clear()
        self.kv.addItem("(default)", "")
        for value in KV_CHOICES.get(engine_id, ()):
            self.kv.addItem(value, value)
        self._select(self.kv, getattr(opts, "kv", ""))
        self.kv.blockSignals(False)
        self.slots.set_value(getattr(opts, "slots", 0), 0, "")
        self.threads.set_value(getattr(opts, "threads", 0), 0, "")
        self.idle_mode.blockSignals(True)
        self.idle_mode.clear()
        self.idle_mode.addItem(INHERIT, "")
        for mode in IDLE_MODES[engine_id]:
            self.idle_mode.addItem(mode, mode)
        self._select(self.idle_mode, getattr(opts, "idle_mode", ""))
        self.idle_mode.blockSignals(False)
        self.idle_seconds.set_value(getattr(opts, "idle_seconds", 0), g.idle_seconds, "from Global")
        # sidecar pickers
        sug = self._sug
        mmproj = getattr(opts, "mmproj", "") if engine.mmproj_key else ""
        self.mmproj.set_options(mmproj, sug.mmproj_candidates if sug else [])
        self.draft.set_options(self.profile.llamacpp.draft, sug.draft_candidates if sug else [])
        self.lora.set_options(self.profile.llamacpp.lora, sug.lora_candidates if sug else [])
        self.args.setPlainText(self.profile.args)
        self.unset.setText(" ".join(self.profile.unset))
        self.env.setText(" ".join(self.profile.env))

    # ---- speculative decoding ----
    def _info(self, path: str):
        key = paths.norm(path)
        return next((e.info for e in self._entries if e.info and paths.norm(e.path) == key), None)

    def _effective_spec(self) -> tuple[str, str]:
        """The --spec-type value this profile ends up with, and where it comes from."""
        p, ht = self.profile.llamacpp, HelpTable()
        in_args = flag_value(self.profile.args, SPEC_TYPE, ht)
        if in_args is not None:
            return in_args, "From this profile's args" + (", which override this setting." if p.spec_type else ".")
        if p.spec_type:
            return ("" if p.spec_type == SPEC_AUTO else p.spec_type), ""
        if (
            SPEC_TYPE not in self.profile.unset
            and (g := flag_value(self._settings.global_llamacpp.args, SPEC_TYPE, ht)) is not None
        ):
            return g, "From global args."
        return "", ""

    def _refresh_spec(self) -> None:
        was, self._loading = self._loading, True
        if self._engine_id() != "llamacpp":
            self._dtype = None
            self.spec_hint.setText("")
            self._loading = was
            return
        mi = self._entry.info if self._entry else None
        di = self._info(self.profile.llamacpp.draft) if self.profile.llamacpp.draft else None
        self._dtype = catalog.draft_spec_type(mi, di) if mi else None
        auto_ok = catalog.spec_auto_detected(di)
        value, source = self._effective_spec()
        items = [t for t in value.split(",") if t and t != "none"]
        drafts = [t for t in items if t.startswith("draft-")]
        ngrams = [t for t in items if t in NGRAM_TYPES]
        d = drafts[0] if drafts else (SPEC_AUTO if auto_ok and not items else OFF)

        combo = self.spec_draft
        combo.clear()
        if auto_ok:
            combo.addItem(f"Auto (llama-server picks {self._dtype})", SPEC_AUTO)
        if not self.profile.llamacpp.draft:
            combo.addItem("Off", OFF)
        if self._dtype:
            combo.addItem(self._dtype, self._dtype)
        if combo.findData(d) < 0:
            fits = self._dtype == DRAFT_DFLASH and d in DFLASH_FAMILY
            combo.addItem(d if fits else f"{'Off' if d == OFF else d} (doesn't fit this draft)", d)
        combo.setCurrentIndex(combo.findData(d))
        combo.setEnabled(combo.count() > 1)
        self.spec_ngram.setCurrentIndex(max(0, self.spec_ngram.findData(ngrams[0] if ngrams else "")))

        custom = len(drafts) > 1 or len(ngrams) > 1 or len(items) > len(drafts) + len(ngrams)
        hint = [source] if source else []
        if custom:
            hint.append(f"Custom value '{value}'; choosing here replaces it.")
        self.spec_hint.setText(" ".join(hint))
        self._profile_form.setRowVisible(self.spec_hint, bool(hint))
        self._loading = was

    def _spec_edited(self) -> None:
        if self._loading or self.profile is None or self._engine_id() != "llamacpp":
            return
        d, n = self.spec_draft.currentData(), self.spec_ngram.currentData()
        if d == SPEC_AUTO:
            d = self._dtype if n else ""
        elif d == OFF:
            d = ""
        self._apply_spec(",".join(t for t in (d, n) if t) or SPEC_AUTO)

    def _apply_spec(self, value: str) -> None:
        p, prof = self.profile.llamacpp, self.profile
        args = drop_flag(prof.args, SPEC_TYPE, HelpTable())
        if value == p.spec_type and args == prof.args:
            return
        p.spec_type, prof.args = value, args
        p.invalid.pop("spec_type", None)
        self._loading = True
        if self.args.toPlainText().strip() != args:
            self.args.setPlainText(args)
        self._loading = False
        self._refresh_spec()
        self.edited.emit()

    def _args_changed(self) -> None:
        if self._loading or self.profile is None:
            return
        self._set("args", self.args.toPlainText().strip())
        self._refresh_spec()

    def _unset_changed(self, text: str) -> None:
        if self._loading or self.profile is None:
            return
        self._set("unset", text.split())
        self._refresh_spec()

    def _env_changed(self, text: str) -> None:
        if self._loading or self.profile is None:
            return
        try:
            tokens = tokenize(text)
        except ArgError:
            return
        self._set("env", tokens)

    def _draft_changed(self, path: str) -> None:
        if self._loading or self.profile is None:
            return
        old = self._dtype
        self._set_opt("draft", path)
        self._refresh_spec()
        p = self.profile.llamacpp
        if p.spec_type and old and old in p.spec_type.split(",") and old != self._dtype:
            rest = [t for t in p.spec_type.split(",") if t != old]
            auto_ok = catalog.spec_auto_detected(self._info(path) if path else None)
            d = "" if auto_ok and not rest else (self._dtype or "")
            self._apply_spec(",".join(t for t in (d, *rest) if t) or SPEC_AUTO)

    def _engine_changed(self) -> None:
        if self._loading or self.profile is None or self._settings is None:
            return
        new = self.engine.currentData() or "llamacpp"
        if new == self.profile.engine:
            return
        self.profile.engine = new
        if self.profile.runtime:
            rt = self._settings.runtime(self.profile.runtime)
            if rt is None or rt.engine != new:
                self.profile.runtime = ""
        self._loading = True
        self._load_active_views()
        self._loading = False
        self._refresh_spec()
        self.edited.emit()

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        i = combo.findData(value)
        if i < 0:
            combo.addItem(value, value)
            i = combo.count() - 1
        combo.setCurrentIndex(i)

    def _set(self, field: str, value) -> None:
        if not self._loading and self.profile is not None:
            self._assign(self.profile, field, value)

    def _set_opt(self, field: str, value) -> None:
        if self._loading or self.profile is None or not hasattr(self.profile.options, field):
            return
        self._assign(self.profile.options, field, value)

    def _assign(self, obj, field: str, value) -> None:
        """Setting a field here replaces a value that was invalid in the file."""
        fixed = obj.invalid.pop(field, None) is not None
        if getattr(obj, field) != value or fixed:
            setattr(obj, field, value)
            self.edited.emit()

    def show_spec(self, spec: LaunchSpec | None, extra: list[str] = ()) -> None:
        if spec is None:
            self.preview.setPlainText("")
            self.problems.setText("")
            return
        self.preview.setPlainText(format_argv(spec.argv))
        lines = [f"⚠ {m}" for m in extra]
        lines += [("✖ " if d.level == Level.ERROR else "⚠ ") + d.message for d in spec.diagnostics]
        self.problems.setText("\n".join(lines) if lines else "✔ Ready to launch")
        bad = any(d.level == Level.ERROR for d in spec.diagnostics) or extra
        self.problems.setStyleSheet("color: #d23c3c;" if bad else "")
