"""Profile -> engine command line, plus pre-launch validation."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

from llama_launcher.args import ArgError, tokenize
from llama_launcher.catalog import FileEntry, Kind, Suggestion, suggest
from llama_launcher.config import DEFAULT_PROFILE, LlamaOptions, ModelEntry, Profile, Settings
from llama_launcher.engines import get_engine
from llama_launcher.engines.base import (
    BuildRequest,
    Diagnostic,
    Diagnostics,
    Level,
    ProfileKey,
    connect_host,
    ctx_label,
    effective_idle,
    listen_hosts,
    resolve_runtime_name,
    stem,
)
from llama_launcher.gguf import GGUFInfo
from llama_launcher.paths import norm
from llama_launcher.runtimes import Runtime, VersionInfo

__all__ = [
    "Diagnostic",
    "Diagnostics",
    "LaunchSpec",
    "Level",
    "ModelRow",
    "ProfileKey",
    "build",
    "connect_host",
    "ctx_label",
    "effective_idle",
    "global_ctx",
    "listen_hosts",
    "model_rows",
    "resolve_runtime_name",
    "stem",
]


@dataclass
class LaunchSpec:
    key: ProfileKey
    title: str
    runtime: Runtime | None
    version: VersionInfo | None
    argv: list[str]
    env: dict[str, str]
    alias: str
    host: str
    port: int
    idle_mode: str
    idle_seconds: int
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    engine: str = "llamacpp"
    api_key: str = ""
    key_file_flag: str = ""

    @property
    def ok(self) -> bool:
        return not any(d.level == Level.ERROR for d in self.diagnostics)

    @property
    def connect_host(self) -> str:
        return connect_host(self.host)

    @property
    def base_url(self) -> str:
        return f"http://{self.connect_host}:{self.port}"

    def comparable(self) -> tuple:
        """What decides whether a running server is stale."""
        return (tuple(self.argv), tuple(sorted(self.env.items())))


def global_ctx(engine_id: str, args: str) -> int:
    """The engine's context flag value in a raw args string, 0 when absent."""
    try:
        toks = tokenize(args)
    except ArgError:
        return 0
    flags = get_engine(engine_id).context_flags
    for i, t in enumerate(toks[:-1]):
        name, sep, inline = t.partition("=")
        if sep and name in flags and inline.isdigit():
            return int(inline)
        if t in flags and toks[i + 1].isdigit():
            return int(toks[i + 1])
    return 0


def implicit_engine(entry: FileEntry) -> str:
    return "basalt" if entry.path.lower().endswith(".basalt") else "llamacpp"


def implicit_model(entry: FileEntry, sug: Suggestion | None) -> ModelEntry:
    """A scanned model with no profiles.toml entry: one default profile with suggested sidecars."""
    engine = implicit_engine(entry)
    if engine == "llamacpp":
        opts = LlamaOptions(
            draft=(sug.draft if sug else None) or "",
            spec_type=sug.draft_spec if sug else "",
            mmproj=(sug.mmproj if sug else None) or "",
        )
        prof = Profile(DEFAULT_PROFILE, engine="llamacpp", llamacpp=opts)
    else:
        prof = Profile(DEFAULT_PROFILE, engine=engine)
    return ModelEntry(entry.path, profiles=[prof])


@dataclass
class ModelRow:
    model: ModelEntry
    implicit: bool
    exists: bool


def model_rows(configured: list[ModelEntry], entries: list[FileEntry]) -> list[ModelRow]:
    rows: list[ModelRow] = []
    seen = set()
    for m in configured:
        seen.add(norm(m.file))
        rows.append(ModelRow(m, False, os.path.isfile(m.file)))
    for e in entries:
        if e.kind is Kind.MODEL and norm(e.path) not in seen:
            sug = suggest(e, entries) if e.info else None
            rows.append(ModelRow(implicit_model(e, sug), True, True))
    rows.sort(key=lambda r: stem(r.model.file).lower())
    return rows


def build(
    settings: Settings,
    model: ModelEntry,
    profile: Profile,
    runtime: Runtime | None,
    help_table=None,
    version: VersionInfo | None = None,
    ctx_override: int | None = None,
    get_info: Callable[[str], GGUFInfo] | None = None,
    base_env: dict[str, str] | None = None,
) -> LaunchSpec:
    engine = get_engine(profile.engine)
    runtime_name = resolve_runtime_name(settings, profile)
    out = engine.build(
        BuildRequest(
            settings=settings,
            model=model,
            profile=profile,
            runtime=runtime,
            help_table=help_table,
            version=version,
            ctx_override=ctx_override,
            get_info=get_info,
            base_env=base_env,
            runtime_name=runtime_name,
        )
    )
    return LaunchSpec(
        key=ProfileKey.of(model, profile),
        title=f"{stem(model.file)} / {profile.name}",
        runtime=runtime,
        version=version,
        argv=out.argv,
        env=out.env,
        alias=out.alias,
        host=out.host,
        port=out.port,
        idle_mode=out.idle_mode,
        idle_seconds=out.idle_seconds,
        diagnostics=out.diagnostics,
        engine=engine.id,
        api_key=out.api_key,
        key_file_flag=out.key_file_flag,
    )
