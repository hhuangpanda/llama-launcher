"""RustingStrata adapter: `rustingstrata serve --addr H:P --model M ...`."""

from __future__ import annotations

import os
import re

from llama_launcher.args import Flag, Merger
from llama_launcher.config import IDLE_MODES, STRATA_KV_TYPES
from llama_launcher.engines.base import (
    BuildOutput,
    BuildRequest,
    Diagnostics,
    Engine,
    Option,
    build_env,
    check_files,
    effective_idle,
    field_flags,
    invalid_diags,
    parse_env,
    raw_flags,
    single_listen_host,
    stem,
)
from llama_launcher.runtimes import HelpTable, VersionInfo

ADDR = "--addr"
MODEL = "--model"
ALIAS = "--alias"
CTX = "--ctx"
KV = "--kv"
PARALLEL = "--parallel"
THREADS = "--threads"
MMPROJ = "--mmproj"
AUTO_UNLOAD = "--auto-unload"
API_KEY = "--api-key"
SECRET_FLAGS = ("--api-keys",)


def parse_strata_version(text: str) -> VersionInfo:
    m = re.search(r"rustingstrata\s+([^\s]+)", text, re.IGNORECASE)
    if m:
        return VersionInfo(m.group(1), None, "")
    m = re.search(r"\b(\d+\.\d+(?:\.\d+)?(?:[-+][\w.]+)?)", text)
    if m:
        return VersionInfo(m.group(1), None, "")
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return VersionInfo(first or "unknown", None, "")


class RustingStrataEngine(Engine):
    id = "rustingstrata"
    label = "RustingStrata"
    emoji = "🦀"
    server_label = "rustingstrata"
    exe_names = ("rustingstrata-windows-x86_64.exe", "rustingstrata.exe", "rustingstrata")
    model_exts = (".gguf",)
    context_key = "context"
    context_flags = (CTX,)
    kv_keys = ("kv",)
    mmproj_key = "mmproj"
    supports_props = False
    supports_metrics = False
    api_key_env = "STRATA_API_KEY"
    connection_flags = (ADDR, API_KEY, *SECRET_FLAGS)
    idle_flag = AUTO_UNLOAD
    profile_only_flags = (
        # LLM sampling parameters
        "--temp",
        "--top-k",
        "--top-p",
        "--min-p",
        "--presence-penalty",
        "--frequency-penalty",
        "--repeat-penalty",
        "--penalty-last-n",
        "--dry-multiplier",
        "--dry-base",
        "--dry-allowed-length",
        "--seed",
        "--think",
        "--thinking-budget",
        "--reasoning-effort",
    )
    profile_only_prefixes = ("--mtp", "--draft", "--spec")
    env_strip = ("STRATA_API_KEY",)
    reserved = (ADDR, MODEL, API_KEY, *SECRET_FLAGS)
    help_args = None
    global_fields = ("kv",)
    options = (
        Option("context", "Context size", CTX, "int", "context", minimum=256, step=1024, suffix=" tokens"),
        Option("kv", "KV cache", KV, "choice", "kv", STRATA_KV_TYPES, inherit=True),
        Option("slots", "Parallel slots", PARALLEL, "int", "slots", minimum=1, maximum=64),
        Option("threads", "CPU threads", THREADS, "int", "threads", minimum=1, maximum=1024),
        Option("mmproj", "mmproj", MMPROJ, "path", "mmproj"),
        Option("idle_mode", "When idle", kind="choice", semantic="idle_mode", choices=IDLE_MODES["rustingstrata"]),
        Option(
            "idle_seconds",
            "Idle after",
            kind="int",
            semantic="idle_seconds",
            minimum=1,
            maximum=7 * 1440,
            scale=60,
            suffix=" min",
        ),
    )

    def parse_version(self, text: str) -> VersionInfo:
        return parse_strata_version(text)

    def build(self, req: BuildRequest) -> BuildOutput:
        settings, model, profile = req.settings, req.model, req.profile
        diags = Diagnostics()
        invalid_diags(model, profile, diags)
        help_table = req.help_table or HelpTable()
        runtime = req.runtime
        if runtime is None:
            diags.error(f"no rustingstrata runtime configured (profile runtime '{req.runtime_name}')")
        if not model.file.lower().endswith(".gguf"):
            diags.error(
                f"model {os.path.basename(model.file)} is not a .gguf file (rustingstrata only loads .gguf models)"
            )
        alias = profile.alias or stem(model.file)
        idle_mode, idle_seconds = effective_idle(self, settings, profile)
        host = single_listen_host(self, settings, diags)
        p = profile.rustingstrata
        g = settings.global_rustingstrata
        m = Merger(help_table)
        m.add([Flag(MODEL, model.file, "model"), Flag(ALIAS, alias, "profile")])
        m.add(field_flags(g, {"kv": KV}, "global"))
        m.add(raw_flags(self, g.args, "global args", help_table, runtime, diags))
        for u in profile.unset:
            if u in self.reserved:
                diags.error(f"unset: {u} can't be removed")
            else:
                m.remove(u)
        if p.context:
            m.add([Flag(CTX, str(p.context), "profile")])
        if p.kv:
            m.add([Flag(KV, p.kv, "profile")])
        if p.slots:
            m.add([Flag(PARALLEL, str(p.slots), "profile")])
        if p.threads:
            m.add([Flag(THREADS, str(p.threads), "profile")])
        if p.mmproj:
            m.add([Flag(MMPROJ, p.mmproj, "profile")])
        if idle_mode == "off":
            m.remove(AUTO_UNLOAD)
        else:
            m.add([Flag(AUTO_UNLOAD, str(idle_seconds), "idle")])
        m.add(raw_flags(self, profile.args, "profile args", help_table, runtime, diags))
        if req.ctx_override:
            m.add([Flag(CTX, str(req.ctx_override), "one-shot")])

        argv = (runtime.command() if runtime else [self.exe_names[0]]) + [
            "serve",
            ADDR,
            f"{host}:{settings.port}",
            *m.argv(),
        ]
        env = build_env(self, req.base_env, settings.api_key, extra=parse_env(profile.env))
        check_files(diags, [("model", model.file), ("mmproj", p.mmproj)])
        if runtime is not None and (problem := runtime.check()):
            diags.error(problem)
        return BuildOutput(
            argv=argv,
            env=env,
            alias=(m.get(ALIAS).value if m.get(ALIAS) else alias),
            host=host,
            port=settings.port,
            idle_mode=idle_mode,
            idle_seconds=idle_seconds,
            api_key=settings.api_key,
            diagnostics=diags,
        )
