import subprocess
import sys
import uuid
import winreg
from pathlib import Path

import gguf_builder as gb
import pytest
from conftest import FIXTURES
from helpers import FAKE, free_port
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMenu

from llama_launcher import startup
from llama_launcher.__main__ import App
from llama_launcher.config import Config, LlamaGlobalOptions, LlamaOptions, ModelEntry, Profile, RuntimeEntry
from llama_launcher.controller import Controller
from llama_launcher.engines import get_engine
from llama_launcher.launch import ProfileKey
from llama_launcher.runtimes import Runtime
from llama_launcher.server import ServerManager, State, Status
from llama_launcher.single_instance import QUIT, SHOW_SETTINGS

TEST_RUN_KEY = r"Software\llama-launcher-test\Run"
ROOT = Path(__file__).parents[2]


@pytest.fixture
def env(tmp_path, qtbot):
    llm = gb.llm_folder(tmp_path / "LLM")
    cfg = Config(tmp_path / "home" / "settings.toml", tmp_path / "home" / "profiles.toml")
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
    mgr = ServerManager(tmp_path / "logs", tmp_path / "cwd", ready_timeout=10, poll=0.05, idle_poll=0.2)
    c = Controller(cfg, mgr, runtime_factory=lambda e: Runtime(e.name, e.path, command_prefix=FAKE, engine=e.engine))
    c.startup_key = TEST_RUN_KEY
    app = App(c, instance_name=f"llama-launcher-test-{uuid.uuid4().hex}")
    yield app, c, llm, swift
    if app.window:
        app.window.dirty = False
        app.window.close()
    c.shutdown()
    app.tray.icon.hide()
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, TEST_RUN_KEY)
    except OSError:
        pass


def actions(menu: QMenu) -> dict:
    out = {}
    for a in menu.actions():
        if a.menu():
            out[a.text()] = actions(a.menu())
        elif a.objectName().startswith("profile:"):
            out[a.objectName()] = a
        elif a.text():
            out[a.text()] = a
    return out


def second_launch(name: str, message: bytes) -> subprocess.Popen:
    """Sends message the way a second app launch does: from its own process, while this one keeps serving."""
    code = (
        "import sys\n"
        "from PySide6.QtCore import QCoreApplication\n"
        "from llama_launcher.single_instance import notify_existing\n"
        "app = QCoreApplication([])\n"
        f"sys.exit(0 if notify_existing({name!r}, {message!r}) else 1)\n"
    )
    return subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)


# U1 + U10
def test_settings_single_instance(env, qtbot):
    app, *_ = env
    assert app.window is None
    launch = second_launch(app.instance.name, SHOW_SETTINGS)
    qtbot.waitUntil(lambda: app.window is not None and app.window.isVisible(), timeout=10000)
    assert launch.wait(10) == 0  # it found the instance, so a real second launch would exit here
    assert app.open_settings() is app.window
    assert len([w for w in QApplication.topLevelWidgets() if w.__class__.__name__ == "SettingsWindow"]) == 1


# U11
def test_quit_message_quits_like_the_tray(env, qtbot, monkeypatch):
    app, *_ = env
    quits = []
    monkeypatch.setattr(app, "quit", lambda: quits.append(True))  # the real one would end the test's Qt app
    launch = second_launch(app.instance.name, QUIT)
    qtbot.waitUntil(lambda: quits == [True], timeout=10000)
    assert launch.wait(10) == 0
    assert app.window is None  # it didn't open Settings instead


# U2
def test_settings_is_taskbar_window(env):
    app, *_ = env
    w = app.open_settings()
    flags = w.windowFlags()
    assert w.isWindow() and w.parent() is None
    assert (flags & Qt.Tool) != Qt.Tool and (flags & Qt.SplashScreen) != Qt.SplashScreen


# U3
def test_tray_menu_from_config(env):
    app, c, llm, swift = env
    app.tray.rebuild()
    menu = actions(app.tray.menu)
    swift_menu = menu["Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"]
    assert list(swift_menu)[:3] == ["profile:swift-orca", "profile:mtp", "Context for the next start"]
    assert swift_menu["profile:mtp"].text() == "🦙 Start mtp (up to 256k)"
    assert swift_menu["profile:swift-orca"].text() == "🦙 Start swift-orca (100k)"
    assert not swift_menu["Profile default"].icon().isNull() and "128k" in swift_menu
    assert all(not a.isCheckable() for a in app.tray._model_menus[0]._starts.values())
    assert "256k" in swift_menu and "384k" not in swift_menu and "4k" not in swift_menu  # trained ctx 256k
    single = menu["Qwen3.6-35B-A3B-UD-Q4_K_M"]
    assert "profile:default_profile" in single and "Profile default (up to 256k)" in single
    assert not menu["Stop"].isEnabled() and not menu["Restart to apply changes"].isVisible()
    for t in ("Open web UI", "Copy model id", "Copy curl example"):
        assert not menu[t].isEnabled()


# U4 + live refresh: the open menu follows the server state without a rebuild
def test_start_from_tray_updates_menu_live(env, qtbot):
    app, c, llm, swift = env
    app.tray.rebuild()
    menu = actions(app.tray.menu)
    sub = menu["Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"]
    sub["profile:mtp"].trigger()

    def head():
        return app.tray.header_lines()[0]

    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)
    qtbot.waitUntil(lambda: head().startswith("Running"))
    assert sub["profile:mtp"].text() == "🦙 Restart mtp (up to 256k)"
    assert menu["Stop"].isEnabled() and menu["Open web UI"].isEnabled()
    assert [mm.running for mm in app.tray._model_menus if mm.name.startswith("Qwen3.8-27B-Swift")] == [True]
    menu["Stop"].trigger()
    qtbot.waitUntil(lambda: head() == "Stopped")
    assert sub["profile:mtp"].text() == "🦙 Start mtp (up to 256k)"


# clicks on sticky items keep the menu open
def test_menu_stays_open_on_start(env, qtbot):
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    app, c, llm, swift = env
    app.tray.rebuild()
    menu = app.tray.menu
    menu.popup(QPoint(200, 200))
    qtbot.waitExposed(menu)
    stop = next(a for a in menu.actions() if a.text() == "Stop")
    stop.setEnabled(True)
    hits = []
    stop.triggered.connect(lambda: hits.append(1))
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(stop).center())
    assert hits and menu.isVisible()
    settings = next(a for a in menu.actions() if a.text() == "Settings...")
    QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(settings).center())
    qtbot.waitUntil(lambda: not menu.isVisible())


def test_failure_shown_in_tooltip(env, qtbot):
    app, c, llm, swift = env
    gsq = str(llm / "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf")
    c.config.models.append(ModelEntry(gsq, profiles=[Profile("p", args="--spec-type draft-mtp")]))
    c.start(ProfileKey(gsq.lower(), "p"))
    qtbot.waitUntil(lambda: "Failed" in app.tray.icon.toolTip())
    assert "built-in MTP" in c.manager.status.message


# U5 + U6
def test_profile_editor_preview_updates_live(env, qtbot):
    app, c, llm, swift = env
    w = app.open_settings()
    w.tabs.setCurrentIndex(4)
    top = next(
        w.profiles_tab.tree.topLevelItem(i)
        for i in range(w.profiles_tab.tree.topLevelItemCount())
        if w.profiles_tab.tree.topLevelItem(i).text(0).startswith("Qwen3.8-27B-Swift")
    )
    w.profiles_tab.tree.setCurrentItem(top.child(1))
    assert "--spec-type draft-mtp" in w.profiles_tab.editor.preview.toPlainText()
    assert w.profiles_tab.editor.ctx.inherit.isChecked()
    w.profiles_tab.editor.ctx.inherit.setChecked(False)
    w.profiles_tab.editor.ctx.spin.setValue(65536)
    assert "--ctx-size 65536" in w.profiles_tab.editor.preview.toPlainText() and w.dirty
    assert c.config.models[0].profiles[1].llamacpp.ctx_size == 0  # not saved yet
    # mmproj dropdown lists only the 5120-dim projector; picking another file shows an error
    items = [w.profiles_tab.editor.mmproj.combo.itemData(i) for i in range(w.profiles_tab.editor.mmproj.combo.count())]
    assert [p.split("\\")[-1] for p in items if p] == ["Qwen3.8-27B-mmproj-blackfrost-ABLITERATED-Q8_0.gguf"]
    w.profiles_tab.editor.mmproj.combo.addItem("wrong", str(llm / "gemma-4-12B-it-qat-mmproj-F16.gguf"))
    w.profiles_tab.editor.mmproj.combo.setCurrentIndex(w.profiles_tab.editor.mmproj.combo.count() - 1)
    assert "doesn't fit this model" in w.profiles_tab.editor.problems.text()
    w.save()
    c.config.load()
    assert c.config.models[0].profiles[1].llamacpp.ctx_size == 65536


# U14
def test_speculative_row_offers_only_fitting_types(env):
    app, c, llm, swift = env
    w = app.open_settings()
    tab, ed = w.profiles_tab, w.profiles_tab.editor
    top = next(
        tab.tree.topLevelItem(i)
        for i in range(tab.tree.topLevelItemCount())
        if tab.tree.topLevelItem(i).text(0).startswith("Qwen3.8-27B-Swift")
    )
    tab.tree.setCurrentItem(top.child(1))  # built-in MTP, --spec-type draft-mtp in args
    opts = [ed.spec_draft.itemData(i) for i in range(ed.spec_draft.count())]
    assert opts == ["off", "draft-mtp"] and ed.spec_draft.currentData() == "draft-mtp"
    assert "profile's args" in ed.spec_hint.text()
    ed.spec_ngram.setCurrentIndex(ed.spec_ngram.findData("ngram-mod"))
    p = ed.profile
    assert p.llamacpp.spec_type == "draft-mtp,ngram-mod" and p.args == "--spec-draft-n-max 2"
    assert "--spec-type draft-mtp,ngram-mod" in ed.preview.toPlainText() and not ed.spec_hint.text()

    ink = llm / "ink.gguf"
    gb.write_gguf(ink, {"general.architecture": "x", "x.embedding_length": 2304, "tokenizer.ggml.pre": "ink"})
    gb.dflash(llm / "dspark-ink.gguf", "ink", 2304)
    w.folders_tab.rescan()
    top = next(
        tab.tree.topLevelItem(i)
        for i in range(tab.tree.topLevelItemCount())
        if tab.tree.topLevelItem(i).text(0) == "ink"
    )
    tab.tree.setCurrentItem(top.child(0))  # dflash draft auto-attached, no --spec-type anywhere but global
    assert ed.spec_draft.currentData() == "auto"
    opts = [ed.spec_draft.itemData(i) for i in range(ed.spec_draft.count())]
    assert opts == ["auto", "draft-dflash"]
    assert not ed._profile_form.isRowVisible(ed.mtp_hint) and not ed._profile_form.isRowVisible(ed.spec_hint)
    ed.spec_draft.setCurrentIndex(ed.spec_draft.findData("auto"))
    ed.spec_ngram.setCurrentIndex(ed.spec_ngram.findData("ngram-mod"))
    assert "--spec-type draft-dflash,ngram-mod" in ed.preview.toPlainText()  # auto can't coexist with n-gram
    assert ed.spec_draft.currentData() == "draft-dflash"
    ed.spec_ngram.setCurrentIndex(0)
    ed.spec_draft.setCurrentIndex(ed.spec_draft.findData("auto"))
    assert "--spec-type" not in ed.preview.toPlainText() and "✔" in ed.problems.text()

    ed.spec_ngram.setCurrentIndex(ed.spec_ngram.findData("ngram-mod"))
    ed.draft.combo.setCurrentIndex(0)  # draft removed: its type goes with it, n-gram stays
    assert ed.profile.llamacpp.spec_type == "ngram-mod" and ed.spec_draft.currentData() == "off"
    assert "--spec-type ngram-mod" in ed.preview.toPlainText() and "✔" in ed.problems.text()


def test_editing_implicit_model_materializes_it(env):
    app, c, llm, swift = env
    w = app.open_settings()
    top = next(
        w.profiles_tab.tree.topLevelItem(i)
        for i in range(w.profiles_tab.tree.topLevelItemCount())
        if w.profiles_tab.tree.topLevelItem(i).text(0) == "gemma-4-12B-it-qat-UD-Q4_K_XL"
    )
    w.profiles_tab.tree.setCurrentItem(top.child(0))
    assert "--spec-draft-model" in w.profiles_tab.editor.preview.toPlainText()
    w.profiles_tab.editor.args.setPlainText("--spec-type draft-mtp --spec-draft-n-max 3")
    w.save()
    c.config.load()
    gemma = c.config.model(str(llm / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"))
    assert gemma and gemma.profiles[0].llamacpp.draft.endswith("mtp-gemma-4-12B-it-Q4_0.gguf")
    assert gemma.profiles[0].args.endswith("3")


# U7: context is picked per model without starting; it applies on the next start
def test_context_picker_and_save_default(env, qtbot):
    app, c, llm, swift = env
    app.tray.rebuild()
    sub = actions(app.tray.menu)["Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"]
    sub["32k"].trigger()
    assert c.manager.status.state is State.STOPPED and not sub["32k"].icon().isNull()
    assert sub["profile:swift-orca"].text() == "🦙 Start swift-orca (32k)"
    assert sub["profile:mtp"].text() == "🦙 Start mtp (32k)"
    assert not sub["Save picked context as default (start a profile first)"].isEnabled()
    sub["profile:swift-orca"].trigger()
    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)
    assert "32768" in c.manager.status.spec.argv
    c.config.load()
    assert c.config.models[0].profile("swift-orca").llamacpp.ctx_size == 102400
    sub["64k"].trigger()  # running model: pick a new context -> restart offered
    assert actions(app.tray.menu)["Restart to apply changes"].isVisible()
    sub = actions(app.tray.menu)["Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"]  # labels updated live
    sub["Save picked context as default for 'swift-orca'"].trigger()
    text = c.config.profiles_path.read_text()
    assert text.count("ctx_size") == 1 and "ctx_size = 65536" in text
    assert c.next_ctx(swift) is None


# U8
def test_copy_model_id_and_curl(env, qtbot):
    app, c, llm, swift = env
    c.config.settings.api_key = "dummy"
    c.start(ProfileKey(swift.lower(), "mtp"))
    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)
    app.tray.copy_model_id()
    assert QGuiApplication.clipboard().text() == "Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"
    app.tray.copy_curl()
    curl = QGuiApplication.clipboard().text()
    assert f"http://127.0.0.1:{c.settings.port}/v1/chat/completions" in curl
    assert "Authorization: Bearer dummy" in curl and "Qwen3.8-27B-Swift" in curl


# U9
def test_launch_at_startup_toggle(env):
    app, c, *_ = env
    w = app.open_settings()
    w.general_tab.startup.setChecked(True)
    w.save()
    assert startup.is_enabled(TEST_RUN_KEY)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, TEST_RUN_KEY) as k:
        assert "-m llama_launcher" in winreg.QueryValueEx(k, startup.VALUE)[0]
    w.general_tab.startup.setChecked(False)
    w.save()
    assert not startup.is_enabled(TEST_RUN_KEY)


# P7 through the UI: restart badge
def test_restart_badge_after_edit(env, qtbot):
    app, c, llm, swift = env
    c.start(ProfileKey(swift.lower(), "mtp"))
    qtbot.waitUntil(lambda: c.manager.status.state is State.RUNNING, timeout=10000)
    c.config.models[0].profile("mtp").args += " --temp 0.6"
    c.config.save_profiles()
    app.tray.rebuild()
    menu = actions(app.tray.menu)
    assert menu["Restart to apply changes"].isVisible()
    menu["Restart to apply changes"].trigger()
    qtbot.waitUntil(
        lambda: c.manager.status.state is State.RUNNING and "0.6" in c.manager.status.spec.argv, timeout=10000
    )
    app.tray.rebuild()
    assert not actions(app.tray.menu)["Restart to apply changes"].isVisible()


# F4: hand edit picked up by the watcher, broken edit keeps last good config
def test_hand_edit_reloads(env, qtbot):
    app, c, llm, swift = env
    errors = []
    c.config_error.connect(errors.append)
    text = c.config.profiles_path.read_text().replace('name = "mtp"', 'name = "mtp2"')
    c.config.profiles_path.write_text(text)
    qtbot.waitUntil(lambda: c.config.models[0].profiles[1].name == "mtp2", timeout=5000)
    problems = []
    c.config_problems.connect(problems.extend)
    c.config.profiles_path.write_text(text + "\nfuture_key = 1\n")
    qtbot.waitUntil(lambda: bool(problems), timeout=5000)
    assert "unknown key 'future_key'" in problems[0] and c.config.models[0].profiles[1].name == "mtp2"
    c.config.profiles_path.write_text("[[models]\n")
    qtbot.waitUntil(lambda: bool(errors), timeout=5000)
    assert c.config.models[0].profiles[1].name == "mtp2"


def test_inherit_toggle_and_minutes(env):
    app, c, llm, swift = env
    w = app.open_settings()
    top = next(
        w.profiles_tab.tree.topLevelItem(i)
        for i in range(w.profiles_tab.tree.topLevelItemCount())
        if w.profiles_tab.tree.topLevelItem(i).text(0).startswith("Qwen3.8-27B-Swift")
    )
    w.profiles_tab.tree.setCurrentItem(top.child(0))
    assert not w.profiles_tab.editor.ctx.inherit.isChecked() and w.profiles_tab.editor.ctx.spin.value() == 102400
    w.profiles_tab.editor.ctx.inherit.setChecked(True)  # back to inherit
    assert (
        w.profiles_tab.editor.profile.llamacpp.ctx_size == 0
        and "--ctx-size" not in w.profiles_tab.editor.preview.toPlainText()
    )
    w.profiles_tab.editor.idle_mode.setCurrentIndex(w.profiles_tab.editor.idle_mode.findData("sleep"))
    w.profiles_tab.editor.idle_seconds.inherit.setChecked(False)
    w.profiles_tab.editor.idle_seconds.spin.setValue(5)
    assert (
        w.profiles_tab.editor.profile.llamacpp.idle_seconds == 300
        and "--sleep-idle-seconds 300" in w.profiles_tab.editor.preview.toPlainText()
    )
    llama_global = w.global_tab.pages["llamacpp"]
    llama_global.idle_s.setValue(90)
    assert w.settings.global_llamacpp.idle_seconds == 5400 and llama_global.idle_s.suffix() == " min"


def test_global_tab_has_engine_subtabs(env):
    app, c, *_ = env
    w = app.open_settings()
    gtab = w.global_tab
    w.tabs.setCurrentWidget(gtab)
    assert [gtab.tabs.tabText(i) for i in range(gtab.tabs.count())] == ["llama.cpp", "Basalt", "RustingStrata"]
    llama, basalt, strata = (gtab.pages[e] for e in ("llamacpp", "basalt", "rustingstrata"))
    assert list(llama.choices) == ["cache_type_k", "cache_type_v"] and llama.choices["cache_type_k"].isVisibleTo(w)
    assert list(basalt.choices) == ["kv"] and basalt.choices["kv"].currentData() == "int8"
    assert list(strata.choices) == ["kv"] and strata.choices["kv"].currentData() == "q8"
    assert [llama.idle.itemData(i) for i in range(llama.idle.count())] == ["sleep", "stop", "off"]
    assert [basalt.idle.itemData(i) for i in range(basalt.idle.count())] == ["unload", "off"]
    gtab.tabs.setCurrentIndex(1)
    assert basalt.args.isVisible() and not llama.args.isVisible()
    basalt.choices["kv"].setCurrentIndex(basalt.choices["kv"].findData("nvfp4"))
    basalt.args.setPlainText("--max-running 2")
    basalt.idle_s.setValue(30)
    assert w.settings.global_basalt.kv == "nvfp4"
    assert w.settings.global_basalt.args == "--max-running 2"
    assert w.settings.global_basalt.idle_seconds == 1800
    assert w.settings.global_llamacpp.args == "--flash-attn on"  # untouched
    w.save()
    c.config.load()
    assert c.config.settings.global_basalt.kv == "nvfp4"
    assert c.config.settings.global_basalt.args == "--max-running 2"
    assert c.config.settings.global_llamacpp.args == "--flash-attn on"


def test_settings_window_shrinks_and_profile_rows_are_compact(env, qtbot):
    from PySide6.QtWidgets import QPushButton

    app, c, *_ = env
    w = app.open_settings()
    qtbot.waitExposed(w)
    assert w.height() <= 760
    w.resize(1000, 520)
    qtbot.waitUntil(lambda: w.height() == 520, timeout=2000)
    w.tabs.setCurrentWidget(w.runtimes_tab)
    qtbot.waitUntil(lambda: w.runtimes_tab.isVisible(), timeout=2000)
    for b in w.runtimes_tab.findChildren(QPushButton):
        if b.text() in ("Add folder...", "Remove"):
            assert b.isVisibleTo(w.runtimes_tab) and b.geometry().bottom() <= w.runtimes_tab.height()
    for combo in w.runtimes_tab.defaults.values():
        assert combo.isVisibleTo(w.runtimes_tab)
    w.tabs.setCurrentWidget(w.profiles_tab)
    qtbot.waitUntil(lambda: w.profiles_tab.isVisible(), timeout=2000)
    ed = w.profiles_tab.editor
    assert ed.name.parent() is ed._name_alias_row and ed.alias.parent() is ed._name_alias_row
    assert ed.engine.parent() is ed._engine_runtime_row and ed.runtime.parent() is ed._engine_runtime_row
    assert ed.idle_mode.parent() is ed._idle_wrap and ed.idle_seconds.parent() is ed._idle_wrap
    assert w.profiles_tab.editor_scroll.verticalScrollBar().maximum() > 0
    w.close()


def test_profile_editor_engine_switch_filters_runtime_and_fields(env):
    app, c, llm, swift = env
    c.config.settings.runtimes.append(RuntimeEntry("strata", str(FIXTURES), "rustingstrata"))
    w = app.open_settings()
    tab, ed = w.profiles_tab, w.profiles_tab.editor
    top = next(
        tab.tree.topLevelItem(i)
        for i in range(tab.tree.topLevelItemCount())
        if tab.tree.topLevelItem(i).text(0).startswith("Qwen3.8-27B-Swift")
    )
    tab.tree.setCurrentItem(top.child(0))
    assert ed.engine.currentData() == "llamacpp"
    assert [ed.runtime.itemData(i) for i in range(ed.runtime.count())] == ["", "fake"]
    assert ed.ctx.spin.value() == 102400 and ed.lora.isVisibleTo(ed) and not ed.threads.isVisibleTo(ed)
    ed.engine.setCurrentIndex(ed.engine.findData("rustingstrata"))
    assert ed.profile.engine == "rustingstrata"
    assert [ed.runtime.itemData(i) for i in range(ed.runtime.count())] == ["", "strata"]
    assert not ed.lora.isVisibleTo(ed) and not ed.draft.isVisibleTo(ed) and ed.threads.isVisibleTo(ed)
    assert ed.ctx.inherit.isChecked() and ed.ctx.spin.text() == "—" and ed.ctx.note.text() == "engine default"
    assert ed.kv.itemText(0) == "(inherit)" and "--kv q8" in ed.preview.toPlainText()
    ed.ctx.inherit.setChecked(False)
    ed.ctx.spin.setValue(65536)
    assert ed.profile.rustingstrata.context == 65536 and "--ctx 65536" in ed.preview.toPlainText()
    assert ed.profile.llamacpp.ctx_size == 102400  # hidden block preserved
    ed.threads.inherit.setChecked(False)
    ed.threads.spin.setValue(12)
    assert "--threads 12" in ed.preview.toPlainText()
    ed.engine.setCurrentIndex(ed.engine.findData("llamacpp"))
    assert ed.profile.engine == "llamacpp" and ed.ctx.spin.value() == 102400
    assert "--addr" not in ed.preview.toPlainText() and "--ctx-size 102400" in ed.preview.toPlainText()
    w.save()
    c.config.load()
    saved = c.config.models[0].profile("swift-orca")
    assert saved.engine == "llamacpp" and saved.llamacpp.ctx_size == 102400
    assert saved.rustingstrata.context == 65536 and saved.rustingstrata.threads == 12


def test_basalt_model_scanned_and_previewed(env):
    app, c, llm, swift = env
    (llm / "qwen.sw.basalt").write_bytes(b"BASALT")
    c.config.settings.runtimes.append(RuntimeEntry("bs", str(FIXTURES), "basalt"))
    w = app.open_settings()
    w.folders_tab.rescan()
    tab, ed = w.profiles_tab, w.profiles_tab.editor
    top = next(
        tab.tree.topLevelItem(i)
        for i in range(tab.tree.topLevelItemCount())
        if tab.tree.topLevelItem(i).text(0) == "qwen.sw"
    )
    tab.tree.setCurrentItem(top.child(0))
    assert ed.engine.currentData() == "basalt" and ed.profile.engine == "basalt"
    assert [ed.runtime.itemData(i) for i in range(ed.runtime.count())] == ["", "bs"]
    assert not ed.lora.isVisibleTo(ed) and not ed.draft.isVisibleTo(ed) and not ed.mmproj.isVisibleTo(ed)
    assert [ed.kv.itemData(i) for i in range(ed.kv.count())][:3] == ["", "fp16", "int8"]
    assert ed.kv.itemText(0) == "(inherit)" and "--kv int8" in ed.preview.toPlainText()
    assert ed.ctx.inherit.isChecked() and ed.ctx.spin.text() == "—" and ed.ctx.note.text() == "engine default"
    ed.kv.setCurrentIndex(ed.kv.findData("nvfp4"))
    ed.ctx.inherit.setChecked(False)
    ed.ctx.spin.setValue(32768)
    ed.slots.inherit.setChecked(False)
    ed.slots.spin.setValue(2)
    preview = ed.preview.toPlainText()
    assert " serve " in preview and "qwen.sw.basalt" in preview
    assert "--max-context 32768" in preview and "--kv nvfp4" in preview and "--max-running 2" in preview
    assert "--idle-unload 3600" in preview and "✔" in ed.problems.text()


def test_rescan_reports_counts(env):
    app, c, llm, swift = env
    w = app.open_settings()
    gb.model(llm / "new-model.gguf", "qwen35", 5120)
    w.folders_tab.rescan()
    assert "7 models, 3 mmproj, 1 draft, 1 lora" in w.folders_tab.scan_status.text()
    assert any(e.path.endswith("new-model.gguf") for e in c.entries)


def test_file_table_sorts_by_any_column_and_keeps_it_on_rescan(env):
    app, c, llm, swift = env
    t = app.open_settings().folders_tab.file_table

    def column(col):
        return [t.item(r, col).text() for r in range(t.rowCount())]

    t.sortByColumn(1, Qt.AscendingOrder)
    kinds = column(1)
    assert kinds == sorted(kinds) and kinds[0] == "draft"
    app.open_settings().folders_tab.rescan()
    assert column(1) == sorted(column(1))
    t.sortByColumn(3, Qt.AscendingOrder)
    sizes = [int(v.split()[1]) for v in column(3) if v.startswith("embedding ") and v.split()[1].isdigit()]
    assert sizes == sorted(sizes) and 1024 in sizes and 5120 in sizes  # numeric: 1024 before 5120 and 2048


def test_listen_hint(env):
    app, c, *_ = env
    w = app.open_settings()
    assert w.general_tab.listen_hint.text().startswith("This PC only")
    w.general_tab.listen.setCurrentText("0.0.0.0")
    assert w.general_tab.listen_hint.text().startswith("All networks") and w.settings.listen == "0.0.0.0"


def test_info_button_is_a_tooltip(env, qtbot):
    from PySide6.QtWidgets import QToolButton, QToolTip

    app, *_ = env
    w = app.open_settings()
    w.tabs.setCurrentIndex(3)
    qtbot.waitExposed(w)
    w.activateWindow()
    qtbot.waitUntil(lambda: QApplication.activeWindow() is w)
    btn = next(b for b in w.findChildren(QToolButton) if b.text() == "?" and b.isVisible())
    assert "sleep" in btn.toolTip()
    btn.click()
    qtbot.waitUntil(QToolTip.isVisible)
    assert "unloads the model" in QToolTip.text()
    assert not [x for x in QApplication.topLevelWidgets() if x.isVisible() and x.inherits("QMessageBox")]


def test_engine_icons_in_tray_and_runtimes(env):
    app, c, llm, swift = env
    c.config.settings.runtimes = [
        RuntimeEntry("llama", str(FIXTURES), "llamacpp"),
        RuntimeEntry("basalt", str(FIXTURES), "basalt"),
        RuntimeEntry("strata", str(FIXTURES), "rustingstrata"),
    ]
    c.config.models[0].profiles[0].engine = "rustingstrata"
    c.config.models[0].profiles[1].engine = "basalt"
    app.tray.rebuild()
    sub = actions(app.tray.menu)["Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS"]
    assert sub["profile:swift-orca"].text() == f"{get_engine('rustingstrata').emoji} Start swift-orca (engine default)"
    assert sub["profile:mtp"].text() == f"{get_engine('basalt').emoji} Start mtp (engine default)"
    model_menu = next(a for a in app.tray.menu.actions() if a.menu() and a.text().startswith("Qwen3.8-27B-Swift"))
    assert model_menu.icon().isNull()
    w = app.open_settings()
    table = w.runtimes_tab.table
    cells = {table.item(r, 1).text(): table.item(r, 1).icon() for r in range(table.rowCount())}
    assert set(cells) == {"llama.cpp", "Basalt", "RustingStrata"}
    assert all(not icon.isNull() for icon in cells.values())
    assert table.columnWidth(3) >= round(table.horizontalHeader().defaultSectionSize() * 1.25)
    assert len({get_engine(e).emoji for e in ("llamacpp", "basalt", "rustingstrata")}) == 3


def test_wheel_combo_spin_and_revert(env, qtbot):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QSpinBox

    from llama_launcher.ui.widgets import WheelComboBox, WheelSpinBox

    app, c, *_ = env
    w = app.open_settings()
    combos = w.findChildren(QComboBox)
    assert combos and all(isinstance(combo, WheelComboBox) for combo in combos)
    spinner = w.findChildren(QSpinBox)
    assert spinner and all(isinstance(spin, WheelSpinBox) for spin in spinner)

    def wheel():
        return QWheelEvent(
            QPointF(1, 1),
            QPointF(1, 1),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.ScrollUpdate,
            False,
        )

    combo = next(combo for combo in combos if combo.count() > 1)
    combo.setCurrentIndex(0)
    QApplication.sendEvent(combo, wheel())
    assert combo.currentIndex() == 0
    port = w.general_tab.port
    port_value = port.value()
    port.setFocus()
    QApplication.sendEvent(port, wheel())
    assert port.value() == port_value

    assert "Discard unsaved changes" in w.revert_btn.toolTip()
    port.setValue(port_value + 1)
    assert w.dirty and w.revert_btn.isEnabled()
    w.revert_btn.click()
    assert not w.dirty and not w.revert_btn.isEnabled() and port.value() == port_value


def test_status_line_shows_running_context(env, qtbot):
    app, c, llm, swift = env
    app.tray.header_px = 1000  # wide enough that nothing scrolls
    app.tray.rebuild()
    c.start(ProfileKey(swift.lower(), "swift-orca"))
    lines = app.tray.header_lines
    want = (
        "Running (idle) Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS / swift-orca",
        "100k context, llama.cpp b11860 (df9beac71)",
    )
    qtbot.waitUntil(lambda: lines() == want, timeout=10000)


def test_long_header_uses_full_width_and_scrolls_at_constant_size(env, qtbot):
    app, c, llm, swift = env
    app.tray.header_px = 200
    c.start(ProfileKey(swift.lower(), "swift-orca"))
    qtbot.waitUntil(lambda: c.manager.status.busy is False, timeout=10000)
    full = "Running (idle) Qwen3.8-27B-Swift-1.5-ajgazin-Orca-MTP-RCO-IQ3_XXS / swift-orca"
    menu = app.tray.menu
    menu.popup(menu.pos())
    qtbot.waitExposed(menu)
    label = app.tray.header.labels[0]
    fm = label.fontMetrics()

    def head():
        return app.tray.header_lines()[0]

    width = label.contentsRect().width()
    assert width > 200  # the header takes the menu's width, not just its minimum
    assert fm.horizontalAdvance(full) > width, "test text must be wider than the header"
    assert full.startswith(head()) and width - fm.horizontalAdvance("W") < fm.horizontalAdvance(head()) <= width
    qtbot.waitUntil(lambda: full[1:].startswith(head()), timeout=2000)  # dropped one char
    sizes, texts = set(), set()
    for _ in range(8):
        qtbot.wait(260)
        sizes.add((menu.width(), menu.height()))
        texts.add(head())
        assert fm.horizontalAdvance(head()) <= width
    assert len(texts) > 1 and len(sizes) == 1, sizes  # text moves, menu doesn't resize
    menu.hide()


def test_menu_keeps_size_and_stays_on_screen_when_a_model_starts(env, qtbot):
    app, c, llm, swift = env
    menu = app.tray.menu
    area = QGuiApplication.primaryScreen().availableGeometry()
    menu.popup(area.bottomRight())  # opened at the corner, like a tray icon
    qtbot.waitExposed(menu)
    size = menu.size()
    assert area.contains(menu.geometry())
    assert app.tray.header_lines()[1] == f"port {c.settings.port}"  # second line already present when stopped
    c.start(ProfileKey(swift.lower(), "swift-orca"))
    qtbot.waitUntil(
        lambda: c.manager.status.state is State.RUNNING and "context" in app.tray.header_lines()[1], timeout=10000
    )
    assert menu.size() == size and area.contains(menu.geometry())
    menu.hide()


# U12
def test_started_toast_and_menu_icons(env, qtbot):
    app, *_ = env
    app.tray.rebuild()
    for a in app.tray.menu.actions():
        if not a.text() or a.isSeparator():
            continue
        if a.menu() is not None and a.menu().actions()[0].objectName().startswith("profile:"):
            assert a.icon().isNull()  # model rows have no single engine
        else:
            assert not a.icon().isNull()
    app.show_started()
    toast = app._toast
    qtbot.waitUntil(toast.isVisible)
    area = QGuiApplication.primaryScreen().availableGeometry()
    assert area.contains(toast.frameGeometry())
    with qtbot.waitSignal(toast.destroyed, timeout=5000):
        qtbot.mouseClick(toast, Qt.LeftButton)
    qtbot.waitUntil(app.tray.menu.isVisible)
    app.tray.menu.hide()


# U13
def test_live_log_viewer(env, qtbot):
    from llama_launcher.ui import log_view

    app, c, _, _ = env
    log = c.manager.server_log
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("# header\n", encoding="utf-8")
    app.tray.rebuild()
    logs = next(a.menu() for a in app.tray.menu.actions() if a.text() == "Logs")
    assert [a.text() for a in logs.actions()] == [
        "View server log (live)",
        "Open server log",
        "Open previous server log",
        "Open logs folder",
    ]
    assert all(not a.icon().isNull() for a in logs.actions())
    logs.actions()[0].trigger()
    v = log_view._open[log]
    assert log_view.show_log(log) is v
    v.timer.setInterval(20)
    with open(log, "a", encoding="utf-8") as f:
        f.write("loading model\nserver is listening\n")
    qtbot.waitUntil(lambda: "server is listening" in v.text.toPlainText(), timeout=3000)
    v.close()
    qtbot.waitUntil(lambda: log not in log_view._open, timeout=3000)


def test_port_in_use_notifies_once_per_takeover(env, monkeypatch):
    app, *_ = env  # nothing launched from this app: servers started elsewhere still notify
    shown = []
    monkeypatch.setattr(app.tray, "notify", lambda title, text, error=False: shown.append(title))
    watch = "port 1 is in use by another program"
    app.tray.on_status(Status(State.EXTERNAL, message=watch))
    app.tray.on_status(Status(State.EXTERNAL, message=watch, external_ids=["m"]))  # other server finished loading
    assert shown == ["Port in use"]
    click = "port 1 is already in use by another program"
    app.tray.on_status(Status(State.EXTERNAL, message=click, external_ids=["m"]))
    app.tray.on_status(Status(State.EXTERNAL, message=click, external_ids=["m"]))
    assert shown == ["Port in use"] * 3
    app.tray.on_status(Status())
    app.tray.on_status(Status(State.EXTERNAL, message=watch))
    assert len(shown) == 4


def test_failed_save_reports_error_and_keeps_changes(env, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    app, c, *_ = env
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a))
    w = app.open_settings()
    port = w.general_tab.port
    new_port = port.value() + 1
    port.setValue(new_port)
    assert w.dirty
    original = c.config.save_profiles

    def fail():
        raise PermissionError(13, "Access is denied", c.config.profiles_path)

    monkeypatch.setattr(c.config, "save_profiles", fail)
    assert w.save() is False
    assert w.dirty and w.windowTitle().endswith("*") and w.save_btn.isEnabled()
    text = warnings[0][2]
    assert str(c.config.profiles_path) in text and text.count("profiles.toml") == 1
    assert "another program" in text and "Retry" in text and "Editors" not in text
    assert "profiles.toml" in w.status.text()
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Save)
    w.close()
    assert w.isVisible() and w.dirty  # a failed Save on close keeps the window open

    # Retry after the blocking program is closed saves without retyping anything
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Retry)
    calls = []

    def fail_once():
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError(5, "Access is denied", c.config.profiles_path)
        original()

    monkeypatch.setattr(c.config, "save_profiles", fail_once)
    assert w.save() is True
    assert calls == [1, 1]
    assert not w.dirty and not w.windowTitle().endswith("*")
    c.config.load()
    assert c.config.settings.port == new_port


# U16 + U17
def test_general_tab_version_and_profile_name_slash_rejected(env):
    from llama_launcher import __version__

    app, c, *_ = env
    w = app.open_settings()
    assert f"v{__version__}" in w.general_tab.version_label.text()

    w.tabs.setCurrentWidget(w.profiles_tab)
    top = next(
        w.profiles_tab.tree.topLevelItem(i)
        for i in range(w.profiles_tab.tree.topLevelItemCount())
        if w.profiles_tab.tree.topLevelItem(i).text(0).startswith("Qwen3.8-27B-Swift")
    )
    w.profiles_tab.tree.setCurrentItem(top.child(0))
    w.profiles_tab.editor.name.setText("bad/name")
    problems = w.profiles_tab.name_problems()
    assert any("cannot contain '/'" in p for p in problems)
    w.dirty = False
    w.close()


def test_open_settings_avoids_redundant_work_and_uses_warmed_probes(env, monkeypatch):
    from llama_launcher import catalog
    from llama_launcher.ui.tabs import general
    from llama_launcher.ui.tabs.profiles import ProfilesTab

    app, c, *_ = env
    c.warm_probes()
    assert c.probe.runs == 1

    counts = {"scan": 0, "profiles_load": 0, "ts": 0}
    real_scan, real_load, real_ts = catalog.scan, ProfilesTab.load, general.tailscale_ipv4

    def count_scan(*a, **k):
        counts["scan"] += 1
        return real_scan(*a, **k)

    def count_load(self, *a, **k):
        counts["profiles_load"] += 1
        return real_load(self, *a, **k)

    def count_ts():
        counts["ts"] += 1
        return real_ts()

    monkeypatch.setattr(catalog, "scan", count_scan)
    monkeypatch.setattr(ProfilesTab, "load", count_load)
    monkeypatch.setattr(general, "tailscale_ipv4", count_ts)

    w = app.open_settings()
    assert counts == {"scan": 1, "profiles_load": 1, "ts": 1}
    assert c.probe.runs == 1  # reused warmed probe cache
    w.close()
