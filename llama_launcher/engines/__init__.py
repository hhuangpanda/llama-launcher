"""Inference engine adapters, registered by id."""

from __future__ import annotations

from llama_launcher.engines.basalt import BasaltEngine
from llama_launcher.engines.base import Engine
from llama_launcher.engines.llamacpp import LlamaCPPEngine
from llama_launcher.engines.rustingstrata import RustingStrataEngine

ENGINE_CLASSES = (LlamaCPPEngine, BasaltEngine, RustingStrataEngine)
ENGINES: dict[str, Engine] = {cls.id: cls() for cls in ENGINE_CLASSES}


def get_engine(engine_id: str) -> Engine:
    return ENGINES.get(engine_id, ENGINES["llamacpp"])


def engine_ids() -> tuple[str, ...]:
    return tuple(ENGINES)


__all__ = ["ENGINES", "Engine", "engine_ids", "get_engine"]
