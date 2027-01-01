"""What more than one of these tests is given."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from bucket import Bucket


@pytest.fixture
async def bucket() -> AsyncIterator[Bucket]:
    made = Bucket()
    async with await asyncio.start_server(made.serve, "127.0.0.1", 0) as server:
        made.url = "http://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
        yield made
