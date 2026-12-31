"""Basalt adapter: `basalt serve MODEL.basalt --host H --port P ...`."""

from __future__ import annotations

import os
import re

from llama_launcher.args import Flag, Merger
from llama_launcher.config import BASALT_KV_TYPES, IDLE_MODES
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

HOST = "--host"
PORT = "--port"
ALIAS = "--alias"
MODEL = "--model"
MAX_CONTEXT = "--max-context"
MAX_RUNNING = "--max-running"
KV = "--kv"
IDLE_UNLOAD = "--idle-unload"
API_KEY = "--api-key"
API_KEY_FILE = "--api-key-file"


def parse_basalt_version(text: str) -> VersionInfo:
    m = re.search(r"\bv?(\d+\.\d+(?:\.\d+)?(?:[-+][\w.]+)?)", text)
    if m:
        return VersionInfo(m.group(0), None, "")
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return VersionInfo(first or "unknown", None, "")


class BasaltEngine(Engine):
    id = "basalt"
    label = "Basalt"
    emoji = "🪨"
    server_label = "basalt"
    exe_names = ("basalt.exe",)
    model_exts = (".basalt",)
    context_key = "context"
    context_flags = (MAX_CONTEXT,)
    kv_keys = ("kv",)
    uses_key_file = True
    uses_scratch = True
    supports_props = False
    supports_metrics = False
    api_key_env = ""
    connection_flags = (HOST, PORT, API_KEY, API_KEY_FILE)
    idle_flag = IDLE_UNLOAD
    profile_only_flags = (
        # LLM sampling parameters
        "--temperature",
        "--top-p",
        "--top-k",
        "--min-p",
        "--presence-penalty",
        "--frequency-penalty",
        "--repetition-penalty",
        "--penalty-last-n",
        "--seed",
        "--tfs",
        "--typical",
        "--top-a",
        "--xtc-threshold",
        "--xtc-probability",
        "--dynatemp-min",
        "--dynatemp-max",
        "--dynatemp-exponent",
        "--smoothing-factor",
        "--smoothing-curve",
        "--thinking-temperature",
        "--greedy",
        "--more-samplers",
        "--reasoning-effort",
        "--reasoning-budget-tokens",
        "--thinking-loop-tokens",
        "--thinking-max-codeblocks",
        # MTP / speculative decoding
        "--spec",
        "--drafter",
        "--relaxed-drafting",
        "--suffix-draft",
    )
    profile_only_prefixes = ("--mtp-", "--draft-", "--spec-")
    env_strip = ()
    reserved = (HOST, PORT, MODEL, API_KEY, API_KEY_FILE)
    help_args = None
    global_fields = ("kv",)
    options = (
        Option("context", "Context size", MAX_CONTEXT, "int", "context", minimum=256, step=1024, suffix=" tokens"),
        Option("kv", "KV cache", KV, "choice", "kv", BASALT_KV_TYPES, inherit=True),
        Option("slots", "Parallel slots", MAX_RUNNING, "int", "slots", minimum=1, maximum=64),
        Option("idle_mode", "When idle", kind="choice", semantic="idle_mode", choices=IDLE_MODES["basalt"]),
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
        return parse_basalt_version(text)

    def build(self, req: BuildRequest) -> BuildOutput:
        settings, model, profile = req.settings, req.model, req.profile
        diags = Diagnostics()
        invalid_diags(model, profile, diags)
        help_table = req.help_table or HelpTable()
        runtime = req.runtime
        if runtime is None:
            diags.error(f"no basalt runtime configured (profile runtime '{req.runtime_name}')")
        if not model.file.lower().endswith(".basalt"):
            diags.error(
                f"model {os.path.basename(model.file)} is not a .basalt file (basalt only loads .basalt models)"
            )
        alias = profile.alias or stem(model.file)
        idle_mode, idle_seconds = effective_idle(self, settings, profile)
        host = single_listen_host(self, settings, diags)
        p = profile.basalt
        g = settings.global_basalt
        m = Merger(help_table)
        m.add([Flag(ALIAS, alias, "profile")])
        m.add(field_flags(g, {"kv": KV}, "global"))
        m.add(raw_flags(self, g.args, "global args", help_table, runtime, diags))
        for u in profile.unset:
            if u in self.reserved:
                diags.error(f"unset: {u} can't be removed")
            else:
                m.remove(u)
        if p.context:
            m.add([Flag(MAX_CONTEXT, str(p.context), "profile")])
        if p.kv:
            m.add([Flag(KV, p.kv, "profile")])
        if p.slots:
            m.add([Flag(MAX_RUNNING, str(p.slots), "profile")])
        if idle_mode == "off":
            m.remove(IDLE_UNLOAD)
        else:
            m.add([Flag(IDLE_UNLOAD, str(idle_seconds), "idle")])
        m.add(raw_flags(self, profile.args, "profile args", help_table, runtime, diags))
        if req.ctx_override:
            m.add([Flag(MAX_CONTEXT, str(req.ctx_override), "one-shot")])

        argv = (runtime.command() if runtime else [self.exe_names[0]]) + [
            "serve",
            model.file,
            HOST,
            host,
            PORT,
            str(settings.port),
            *m.argv(),
        ]
        env = build_env(self, req.base_env, settings.api_key, extra=parse_env(profile.env))
        check_files(diags, [("model", model.file)])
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
            key_file_flag=API_KEY_FILE if settings.api_key else "",
            diagnostics=diags,
        )
