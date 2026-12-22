"""Static agent definitions and isolated Postgres schemas for tests."""

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from actant.agents import AgentDefinition
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA, SQLAlchemyRuntimeStores
from actant.runtime.temporal.activities.context import AgentResolver


def static_agents(agents: Mapping[str, AgentDefinition]) -> AgentResolver:
    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        return agents[agent_id]

    return resolve


@asynccontextmanager
async def postgres_stores(schema: str) -> AsyncIterator[SQLAlchemyRuntimeStores]:
    raw = os.environ.get("ACTANT_TEST_POSTGRES_URL")
    if not raw:
        pytest.skip("requires disposable ACTANT_TEST_POSTGRES_URL")
    url = make_url(raw)
    if url.host not in {"localhost", "127.0.0.1"} or url.database != "actant_core_test":
        raise ValueError("test requires local actant_core_test database")
    engine = create_async_engine(url, execution_options={"schema_translate_map": {None: schema}})
    try:
        async with engine.begin() as connection:
            await connection.execute(CreateSchema(schema))
            # The namespace was created in this transaction. No table can
            # exist yet and a failed setup rolls back the schema as well.
            await connection.run_sync(ACTANT_RUNTIME_METADATA.create_all, checkfirst=False)
        try:
            yield SQLAlchemyRuntimeStores(async_sessionmaker(engine, expire_on_commit=False))
        finally:
            # Never drop another test's schema if CREATE failed above.
            async with engine.begin() as connection:
                await connection.execute(DropSchema(schema, cascade=True))
    finally:
        await engine.dispose()
