from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment

from actant.runtime.stores import RuntimeStores
from runtime_fixtures import Host, postgres_stores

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


@pytest.fixture(scope="session")
def temporal_address() -> Iterator[str]:
    """One local Temporal server for the session; each test connects its own client."""
    loop = asyncio.new_event_loop()
    env = loop.run_until_complete(WorkflowEnvironment.start_local())
    yield env.client.service_client.config.target_host
    loop.run_until_complete(env.shutdown())
    loop.close()


@pytest.fixture
async def host(temporal_address: str, stores: RuntimeStores) -> AsyncIterator[Host]:
    host = Host(await Client.connect(temporal_address), stores)
    yield host
    await host.stop()
