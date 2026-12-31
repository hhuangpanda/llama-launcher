"""llama.cpp adapter: llama-server command line, help parsing, GGUF validation."""

from __future__ import annotations

import os
from collections.abc import Callable

from llama_launcher.args import Flag, Merger
from llama_launcher.catalog import GGUFError, GGUFInfo, draft_fits, lora_fits, mmproj_fits
from llama_launcher.config import CACHE_TYPES, IDLE_MODES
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
    stem,
)
from llama_launcher.runtimes import EXE_NAME, HelpTable, VersionInfo, parse_help, parse_version
from llama_launcher.server_flags import (
    ALIAS,
    AUTO_SPEC_MIN_BUILD,
    CACHE_FLAGS,
    CONNECTION,
    CTX_SIZE,
    DFLASH_FAMILY,
    DRAFT_DFLASH,
    DRAFT_MODEL,
    DRAFT_MTP,
    DRAFT_SIMPLE,
    HOST,
    LORA,
    METRICS,
    METRICS_MIN_BUILD,
    MMPROJ,
    MODEL,
    PORT,
    PROFILE_FLAGS,
    RESERVED,
    SLEEP_IDLE_SECONDS,
    SLOTS,
    SPEC_TYPE,
)

ENV_STRIP_PREFIXES = ("LLAMA_ARG_",)
ENV_STRIP = ("LLAMA_API_KEY",)


class LlamaCPPEngine(Engine):
    id = "llamacpp"
    label = "llama.cpp"
    emoji = "🦙"
    server_label = "llama-server"
    exe_names = (EXE_NAME,)
    model_exts = (".gguf",)
    context_key = "ctx_size"
    context_flags = (CTX_SIZE, "-c")
    default_ctx_from_model = True
    default_ctx_hint = "model's trained context; --fit (on by default) lowers it to fit VRAM"
    kv_keys = ("cache_type_k", "cache_type_v")
    mmproj_key = "mmproj"
    supports_props = True
    supports_metrics = True
    env_strip = ENV_STRIP
    env_strip_prefixes = ENV_STRIP_PREFIXES
    api_key_env = "LLAMA_API_KEY"
    connection_flags = CONNECTION
    idle_flag = SLEEP_IDLE_SECONDS
    reserved = RESERVED
    global_fields = ("cache_type_k", "cache_type_v")
    options = (
        Option("ctx_size", "Context size", CTX_SIZE, "int", "context", minimum=256, step=1024, suffix=" tokens"),
        Option("cache_type_k", "K cache", "--cache-type-k", "choice", "kv", CACHE_TYPES, inherit=True),
        Option("cache_type_v", "V cache", "--cache-type-v", "choice", "kv", CACHE_TYPES, inherit=True),
        Option("slots", "Parallel slots", SLOTS, "int", "slots", minimum=1, maximum=1024),
        Option("idle_mode", "When idle", kind="choice", semantic="idle_mode", choices=IDLE_MODES["llamacpp"]),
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
        Option("mmproj", "mmproj", MMPROJ, "path", "mmproj"),
        Option("draft", "Draft file", DRAFT_MODEL, "path", "draft"),
        Option("lora", "LoRA", LORA, "path", "lora"),
        Option("spec_type", "Speculative", SPEC_TYPE, "text", "spec_type"),
    )

    def parse_version(self, text: str) -> VersionInfo:
        return parse_version(text)

    def parse_help(self, text: str) -> HelpTable:
        return parse_help(text)

    def build(self, req: BuildRequest) -> BuildOutput:
        settings, model, profile = req.settings, req.model, req.profile
        diags = Diagnostics()
        invalid_diags(model, profile, diags)
        help_table = req.help_table or HelpTable()
        runtime = req.runtime
        if runtime is None:
            diags.error(f"no llama.cpp runtime configured (profile runtime '{req.runtime_name}')")
        alias = profile.alias or stem(model.file)
        idle_mode, idle_seconds = effective_idle(self, settings, profile)
        p = profile.llamacpp
        g = settings.global_llamacpp
        m = Merger(help_table)
        # 1 managed (model fields)
        m.add([Flag(MODEL, model.file, "model"), Flag(ALIAS, alias, "profile")])
        if p.mmproj:
            m.add([Flag(MMPROJ, p.mmproj, "profile")])
        # 2 global structured
        m.add(field_flags(g, CACHE_FLAGS, "global"))
        # 3 global raw
        m.add(raw_flags(self, g.args, "global args", help_table, runtime, diags))
        # 4 unset
        for u in profile.unset:
            if help_table.canonical(u) in {help_table.canonical(r) for r in RESERVED}:
                diags.error(f"unset: {u} can't be removed")
            else:
                m.remove(u)
        # 5 profile structured
        m.add(field_flags(p, {k: v for k, v in PROFILE_FLAGS.items() if k != "spec_type"}, "profile"))
        if p.slots:
            m.add([Flag(SLOTS, str(p.slots), "profile")])
        if p.spec_type == "auto":
            m.remove(SPEC_TYPE)
        elif p.spec_type:
            m.add([Flag(SPEC_TYPE, p.spec_type, "profile")])
        if idle_mode == "off":
            m.remove(SLEEP_IDLE_SECONDS)
        else:
            m.add([Flag(SLEEP_IDLE_SECONDS, str(idle_seconds), "idle")])
        if req.version and (req.version.build or 0) >= METRICS_MIN_BUILD:
            m.add([Flag(METRICS, None, "status")])
        # 6 profile raw
        prof_flags = raw_flags(self, profile.args, "profile args", help_table, runtime, diags)
        if p.mmproj:
            for f in prof_flags:
                if help_table.canonical(f.flag) == help_table.canonical(MMPROJ):
                    diags.warn(f"profile args {f.flag} overrides the model's mmproj")
        for attr, flag in (("draft", DRAFT_MODEL), ("lora", LORA)):
            if getattr(p, attr):
                for f in prof_flags:
                    if help_table.canonical(f.flag) == help_table.canonical(flag):
                        diags.warn(f"profile args {f.flag} overrides the profile's {attr}")
        if p.spec_type:
            for f in prof_flags:
                if help_table.canonical(f.flag) == help_table.canonical(SPEC_TYPE):
                    diags.warn(f"profile args {f.flag} overrides the profile's speculative decoding setting")
        m.add(prof_flags)
        # 7 one-shot
        if req.ctx_override:
            m.add([Flag(CTX_SIZE, str(req.ctx_override), "one-shot")])

        host = settings.listen or "127.0.0.1"
        argv = (runtime.command() if runtime else [EXE_NAME]) + [HOST, host, PORT, str(settings.port)] + m.argv()
        env = build_env(self, req.base_env, settings.api_key, extra=parse_env(profile.env))
        _validate_files(m, req.get_info, diags, req.version)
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


def _validate_files(
    m: Merger, get_info: Callable[[str], GGUFInfo] | None, diags: Diagnostics, version: VersionInfo | None
) -> None:
    def val(flag):
        f = m.get(flag)
        return f.value if f else None

    model_path, mmproj, draft = val(MODEL), val(MMPROJ), val(DRAFT_MODEL)
    loras = [p.strip() for p in (val(LORA) or "").split(",") if p.strip()]
    check_files(diags, [("model", model_path), ("mmproj", mmproj), ("draft", draft), *(("lora", p) for p in loras)])
    if get_info is None or not model_path or not os.path.isfile(model_path):
        return

    def info(p):
        try:
            return get_info(p)
        except (GGUFError, OSError) as e:
            diags.error(f"can't read {os.path.basename(p)}: {e}")
            return None

    mi = info(model_path)
    if mi is None:
        return
    if mmproj and os.path.isfile(mmproj) and (pi := info(mmproj)) and not mmproj_fits(mi, pi):
        diags.error(
            f"mmproj {os.path.basename(mmproj)} doesn't fit this model "
            f"(projection {', '.join(map(str, pi.projection_dims)) or '?'} vs model embedding {mi.embedding_length})"
        )
    di = None
    if draft and os.path.isfile(draft) and (di := info(draft)) and not draft_fits(mi, di):
        diags.error(f"draft {os.path.basename(draft)} (arch {di.arch}) doesn't fit a {mi.arch} model")
    for lp in loras:
        if os.path.isfile(lp) and (li := info(lp)) and not lora_fits(mi, li):
            diags.error(f"lora {os.path.basename(lp)} (arch {li.arch}) doesn't fit a {mi.arch} model")
    _validate_spec(val(SPEC_TYPE), mi, draft, di, version, diags)
    ctx = val(CTX_SIZE)
    if ctx and ctx.isdigit() and mi.context_length and int(ctx) > mi.context_length:
        diags.warn(f"ctx-size {ctx} is larger than the model's trained context ({mi.context_length})")


def _validate_spec(
    value: str | None,
    mi: GGUFInfo,
    draft: str | None,
    di: GGUFInfo | None,
    version: VersionInfo | None,
    diags: Diagnostics,
) -> None:
    types = [t for t in (value or "").split(",") if t and t != "none"]
    name = os.path.basename(draft) if draft else ""
    dflash = [t for t in types if t in DFLASH_FAMILY]
    if len(dflash) > 1:
        diags.error(f"--spec-type: {', '.join(dflash)} can't be combined")
    if dflash and not (di and di.arch == "dflash"):
        diags.error(f"--spec-type {dflash[0]} needs a DFlash draft" + (f"; {name} isn't one" if draft else ""))
    if DRAFT_MTP in types:
        if di is not None and di.arch == "dflash":
            diags.error(f"draft {name} is a DFlash draft: use {DRAFT_DFLASH}, not {DRAFT_MTP}")
        elif not draft and mi.nextn_layers == 0:
            diags.error("--spec-type draft-mtp needs a draft file or a model with built-in MTP; this model has neither")
    if DRAFT_SIMPLE in types and not draft:
        diags.error(f"--spec-type {DRAFT_SIMPLE} needs a draft file")
    if di is None:
        return
    if di.arch.endswith("-assistant") and DRAFT_MTP not in types:
        diags.error(f"draft {name} is an MTP head: add --spec-type draft-mtp (llama-server crashes without it)")
    elif di.arch == "dflash" and not any(t.startswith("draft-") for t in types):
        if types:
            diags.warn(f"draft {name} is loaded but unused: --spec-type {value} has no {DRAFT_DFLASH}")
        elif version and version.build and version.build < AUTO_SPEC_MIN_BUILD:
            diags.error(f"this llama-server (b{version.build}) doesn't pick a spec type itself: use {DRAFT_DFLASH}")


__all__ = ["LlamaCPPEngine"]
