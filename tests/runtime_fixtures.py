"""Static agent definitions, isolated Postgres schemas and workers for tests."""

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
from temporalio import activity
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema
from temporalio.client import Client
from temporalio.worker import Worker

from actant.agents import AgentDefinition
from actant.infra.blocks import Block
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA, SQLAlchemyRuntimeStores
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import ActivityContext, AgentResolver
from actant.runtime.temporal.types import ThreadInput
from actant.runtime.temporal.workflow import WORKFLOWS, AgentThreadWorkflow
from actant.runtime.types.threads import AgentRun


def static_agents(agents: Mapping[str, AgentDefinition]) -> AgentResolver:
    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        return agents[agent_id]

    return resolve


def _engine(schema: str) -> AsyncEngine:
    raw = os.environ.get("ACTANT_TEST_POSTGRES_URL")
    if not raw:
        pytest.skip("requires disposable ACTANT_TEST_POSTGRES_URL")
    url = make_url(raw)
    if url.host not in {"localhost", "127.0.0.1"} or url.database != "actant_core_test":
        raise ValueError("test requires local actant_core_test database")
    return create_async_engine(url, execution_options={"schema_translate_map": {None: schema}})


@asynccontextmanager
async def open_schema(schema: str) -> AsyncIterator[SQLAlchemyRuntimeStores]:
    """The stores of a schema another process made."""
    engine = _engine(schema)
    try:
        yield SQLAlchemyRuntimeStores(async_sessionmaker(engine, expire_on_commit=False))
    finally:
        await engine.dispose()


@asynccontextmanager
async def postgres_stores(schema: str) -> AsyncIterator[SQLAlchemyRuntimeStores]:
    """The stores of a new schema, dropped at the end."""
    engine = _engine(schema)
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


@dataclass
class Host:
    """Workers on the shared Temporal server, each on a queue of its own, stopped with the test."""

    client: Client
    stores: RuntimeStores
    workers: list[Worker] = field(default_factory=list)

    async def serve(self, context: ActivityContext) -> str:
        """The task queue of a new worker over ``context``."""
        queue = uuid4().hex
        worker = Worker(
            self.client,
            task_queue=queue,
            workflows=WORKFLOWS,
            activities=TemporalRuntimeActivities(context).all,
        )
        await worker.__aenter__()
        self.workers.append(worker)
        return queue

    async def run(
        self,
        queue: str,
        payload: ThreadInput,
        content: str | list[Block],
        *,
        tag: str | None = None,
    ) -> AgentRun:
        """One message to a closed thread, and the run that answered it."""
        await self.stores.messages.enqueue(payload.agent_id, payload.thread_id, content, tag=tag)
        await asyncio.wait_for(
            self.client.execute_workflow(
                AgentThreadWorkflow.run,
                payload,
                id=f"{queue}-{payload.thread_id}",
                task_queue=queue,
            ),
            30,
        )
        return (await self.stores.runs.list_for_thread(payload.agent_id, payload.thread_id))[0]

    async def stop(self) -> None:
        for worker in self.workers:
            await worker.shutdown()


def lose_first_turn_heartbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first attempt of a turn stops beating, as if its worker had died."""
    deliver = activity.heartbeat

    def heartbeat(*details: object) -> None:
        info = activity.info()
        if info.activity_type != "run_turn" or info.attempt > 1:
            deliver(*details)

    monkeypatch.setattr(activity, "heartbeat", heartbeat)
