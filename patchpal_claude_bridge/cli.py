"""``patchpal-claude`` / ``patchpal-claude-autopilot``: PatchPal with the bridge registered.

Both accept every PatchPal option. Without ``--model`` (or ``PATCHPAL_MODEL``) they use
``claude-bridge/<PatchPal's default Claude model>``.
"""

from __future__ import annotations

import os
import sys

from .config import PROVIDER


def _default_model() -> str:
    try:
        from patchpal.config import DEFAULT_MODEL
    except ImportError:
        DEFAULT_MODEL = "anthropic/claude-sonnet-5-5"  # noqa: N806
    name = DEFAULT_MODEL.split("/", 1)[-1]
    return f"{PROVIDER}/{name if name.startswith('claude-') else 'sonnet'}"


def _has_model_arg(argv: list[str]) -> bool:
    return any(arg == "--model" or arg.startswith("--model=") for arg in argv)


def _prepare() -> None:
    from . import register

    register()
    if not _has_model_arg(sys.argv[1:]) and not os.getenv("PATCHPAL_MODEL"):
        os.environ["PATCHPAL_MODEL"] = _default_model()


def main() -> None:
    _prepare()
    from patchpal.cli.interactive import main as patchpal_main

    patchpal_main()


def autopilot() -> None:
    _prepare()
    from patchpal.cli.autopilot import main as autopilot_main

    autopilot_main()


if __name__ == "__main__":
    main()
