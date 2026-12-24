import pytest
from fake_sdk import FakeRegistry

import patchpal_claude_bridge


@pytest.fixture
def bridge(request):
    """Register the provider with a fake Claude Code; yields ``(handler, registry)``.

    Use ``@pytest.mark.parametrize("bridge", [script], indirect=True)`` or set
    ``registry.script`` in the test.
    """
    script = getattr(request, "param", None) or (lambda blocks, turn: [])
    registry = FakeRegistry(script)
    handler = patchpal_claude_bridge.register(client_factory=registry, check_auth=False)
    yield handler, registry
    handler.pool.close_all()
