"""PatchPal extension: use Claude models through Claude Code, on your Claude subscription.

    import patchpal_claude_bridge
    patchpal_claude_bridge.register()

    from patchpal.agent import create_agent
    agent = create_agent(model_id="claude-bridge/claude-sonnet-5-5")

Or run ``patchpal-claude`` instead of ``patchpal``.
"""

from __future__ import annotations

import logging
import threading

__version__ = "0.1.0"

_lock = threading.Lock()
_handler = None


def register(client_factory=None, check_auth: bool = True):
    """Register the ``claude-bridge`` provider and its models with LiteLLM (idempotent).

    Returns the provider instance. ``client_factory`` and ``check_auth`` exist for tests.
    """
    global _handler
    with _lock:
        import litellm

        from .config import PROVIDER, config
        from .models import register_models
        from .provider import ClaudeBridgeLLM

        if _handler is None or client_factory is not None:
            _handler = ClaudeBridgeLLM(client_factory=client_factory, check_auth=check_auth)
        litellm.custom_provider_map = [
            item for item in litellm.custom_provider_map if item.get("provider") != PROVIDER
        ] + [{"provider": PROVIDER, "custom_handler": _handler}]
        try:  # LiteLLM reads custom_provider_map lazily; make it take effect now
            from litellm.utils import custom_llm_setup

            custom_llm_setup()
        except ImportError:
            pass
        register_models()
        if config.DEBUG:
            _enable_debug_log(config.DEBUG_PATH)
        return _handler


def _enable_debug_log(path) -> None:
    logger = logging.getLogger("patchpal_claude_bridge")
    if any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)


__all__ = ["__version__", "register"]
