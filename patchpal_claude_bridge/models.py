"""Make ``claude-bridge/<model>`` known to LiteLLM's model table.

PatchPal sizes its context window (and picks TinyAgent for small windows) from
``litellm.get_model_info``. Bridge models mirror LiteLLM's own entries for the Anthropic
models, so new Claude models show up when LiteLLM adds them, with no table to maintain here.
Costs are left at LiteLLM's Anthropic prices: PatchPal then shows what the turn would have
cost on the API, which the subscription covers.
"""

from __future__ import annotations

import re

import litellm

from .config import PROVIDER

# Claude Code's model aliases (resolved to the current model of each family by Claude Code).
ALIASES = ("opus", "sonnet", "haiku", "fable", "mythos")

_DATED = re.compile(r"-\d{8}$")
_FIELDS = (
    "max_input_tokens",
    "max_output_tokens",
    "max_tokens",
    "supports_vision",
    "supports_prompt_caching",
    "supports_reasoning",
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
)


def anthropic_models() -> dict[str, dict]:
    """LiteLLM's undated Anthropic chat models: ``{"claude-opus-5-5": info, ...}``."""
    models = {}
    for key, info in litellm.model_cost.items():
        if not isinstance(info, dict) or info.get("litellm_provider") != "anthropic":
            continue
        if info.get("mode") != "chat":
            continue
        name = key.split("/", 1)[1] if key.startswith("anthropic/") else key
        if "/" in name or not name.startswith("claude-") or _DATED.search(name):
            continue
        models[name] = info
    return models


def register_models() -> list[str]:
    """Register ``claude-bridge/*`` entries with LiteLLM. Returns the model ids."""
    entries: dict[str, dict] = {}
    for name, info in anthropic_models().items():
        entry = {k: info[k] for k in _FIELDS if k in info}
        entry.update(
            {"litellm_provider": PROVIDER, "mode": "chat", "supports_function_calling": True}
        )
        entries[f"{PROVIDER}/{name}"] = entry
    for alias in ALIASES:
        entries.setdefault(
            f"{PROVIDER}/{alias}",
            {
                "litellm_provider": PROVIDER,
                "mode": "chat",
                "max_input_tokens": 200_000,
                "max_output_tokens": 64_000,
                "supports_function_calling": True,
                "supports_vision": True,
            },
        )
    litellm.register_model(entries)
    return sorted(entries)
