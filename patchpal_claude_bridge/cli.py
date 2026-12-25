"""``patchpal-claude`` / ``patchpal-claude-autopilot``: PatchPal with the bridge registered.
``patchpal-claude-auth``: log the bridge's Claude Code in (``login``, ``status``, ``logout``).

The first two accept every PatchPal option. ``--model`` (or ``PATCHPAL_MODEL``) takes a bare
Claude model id or Claude Code alias (``claude-opus-5-5``, ``opus``), which is run as
``claude-bridge/<model>``. Any other model is an error: in particular ``anthropic/...`` would
bill the API key instead of the subscription. Without a model they use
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


def _bridge_model(name: str, source: str) -> str:
    """``claude-opus-5-5`` / ``opus`` -> ``claude-bridge/<name>``; anything else exits.

    An explicit ``claude-bridge/`` prefix is accepted too."""
    from .models import ALIASES

    model = name.strip()
    if model.startswith(f"{PROVIDER}/"):
        model = model[len(PROVIDER) + 1 :]
    if model and "/" not in model and (model.startswith("claude-") or model in ALIASES):
        return f"{PROVIDER}/{model}"
    prog = os.path.basename(sys.argv[0]) or "patchpal-claude"
    message = (
        f"{prog}: {source} must be a Claude model id or alias "
        f"(e.g. claude-opus-5-5, opus, sonnet), got {name!r}."
    )
    if "/" in model:
        bare = model.split("/", 1)[1]
        if bare.startswith("claude-"):
            message += (
                f" Use '{bare}' without the provider prefix: {model.split('/', 1)[0]}/ "
                "models are billed per token, not to your Claude subscription."
            )
        else:
            message += f" {prog} only runs Claude models; use patchpal for other providers."
    sys.exit(message)


def _rewrite_model_args(argv: list[str]) -> tuple[list[str], bool]:
    """Map every ``--model X`` / ``--model=X`` through ``_bridge_model``.
    Returns the new argv and whether a model was given."""
    out, found, i = [], False, 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--model" and i + 1 < len(argv):
            out += [arg, _bridge_model(argv[i + 1], "--model")]
            found, i = True, i + 2
            continue
        if arg.startswith("--model="):
            out.append("--model=" + _bridge_model(arg.split("=", 1)[1], "--model"))
            found = True
        else:
            out.append(arg)  # a trailing bare --model is left for PatchPal to report
        i += 1
    return out, found


def _prepare() -> None:
    from . import register

    argv, has_model = _rewrite_model_args(sys.argv[1:])
    sys.argv[1:] = argv
    if not has_model:
        env_model = os.getenv("PATCHPAL_MODEL")
        os.environ["PATCHPAL_MODEL"] = (
            _bridge_model(env_model, "PATCHPAL_MODEL") if env_model else _default_model()
        )
    register()


def main() -> None:
    _prepare()
    from patchpal.cli.interactive import main as patchpal_main

    patchpal_main()


def autopilot() -> None:
    _prepare()
    from patchpal.cli.autopilot import main as autopilot_main

    autopilot_main()


def auth_cli() -> None:
    """``patchpal-claude-auth ARGS``: run ``claude auth ARGS`` on the Claude Code the bridge uses.

    Same executable and environment as the bridge, so ``status`` shows what the bridge sees.
    ``status`` also names the executable on stderr, keeping stdout valid JSON."""
    import subprocess

    from .auth import NOT_FOUND, cli_location, merged_env
    from .config import child_env

    path, source = cli_location()
    if not path:
        sys.exit(NOT_FOUND)
    args = sys.argv[1:] or ["--help"]
    if args[0] == "status":
        print(f"Claude Code: {path} ({source})", file=sys.stderr, flush=True)
    try:
        code = subprocess.call([path, "auth", *args], env=merged_env(child_env()))
    except KeyboardInterrupt:
        code = 130
    sys.exit(code)


if __name__ == "__main__":
    main()
