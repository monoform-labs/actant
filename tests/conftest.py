from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import pytest

from actant.runtime.stores import RuntimeStores
from runtime_fixtures import postgres_stores

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# The infra layer's service fixtures (tests/infra/service_fixtures.py) also serve the agent
# side's service-tool tests (tests/test_service.py).
INFRA_TESTS = Path(__file__).resolve().parent / "infra"
if str(INFRA_TESTS) not in sys.path:
    sys.path.insert(0, str(INFRA_TESTS))


@pytest.fixture
async def runtime_stores() -> AsyncIterator[RuntimeStores]:
    """Postgres in a schema of its own (``ACTANT_TEST_POSTGRES_URL``)."""
    async with postgres_stores("test_" + uuid4().hex) as stores:
        yield stores


@pytest.fixture
def stores(runtime_stores: RuntimeStores) -> RuntimeStores:
    """The paired reliability probes use this shorter fixture name."""
    return runtime_stores
