"""colab-heavy-llm: Run maximum-capability GGUF LLMs on Google Colab."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ChatEngine": (".chat_engine", "ChatEngine"),
    "ChatTurnResult": (".chat_engine", "ChatTurnResult"),
    "ConversationStore": (".storage", "ConversationStore"),
    "FitTier": (".planner", "FitTier"),
    "GGUFVariant": (".hf_models", "GGUFVariant"),
    "HFModelSummary": (".hf_models", "HFModelSummary"),
    "HardwareSpec": (".hardware", "HardwareSpec"),
    "IdleAutoStopper": (".runtime_guard", "IdleAutoStopper"),
    "LaunchPlan": (".planner", "LaunchPlan"),
    "LlamaCppInstallation": (".installer", "LlamaCppInstallation"),
    "LlamaServerManager": (".server", "LlamaServerManager"),
    "SessionCostTracker": (".runtime_guard", "SessionCostTracker"),
    "WebSearchClient": (".web_search", "WebSearchClient"),
    "WebSearchResult": (".web_search", "WebSearchResult"),
    "build_launch_plan": (".planner", "build_launch_plan"),
    "detect_hardware": (".hardware", "detect_hardware"),
    "ensure_llama_cpp": (".installer", "ensure_llama_cpp"),
    "inspect_gguf_repo": (".hf_models", "inspect_gguf_repo"),
    "search_gguf_models": (".hf_models", "search_gguf_models"),
}

__all__ = sorted(_EXPORTS.keys())
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        mod = import_module(module_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
