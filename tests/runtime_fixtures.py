"""Shared resolvers, isolated PostgreSQL schemas and local Temporal workers."""

import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy.schema import CreateSchema, DropSchema
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from temporalio.client import WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA, SQLAlchemyRuntimeStores
from actant.agents import AgentDefinition
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.temporal.activities import ActivityContext, TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import AgentResolver
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.runtime.temporal.types import ThreadStateView
from actant.runtime.addresses import legacy


def legacy_handle(
    agent: str, thread: str, run: str, execution: str, *, closes: bool = False
) -> Mock:
    """Supply the full identity and the transition from running to closed on a lost cancel."""
    config = TemporalRuntimeConfig()

    def description(closed=False):
        return Mock(
            id=legacy(config.workflow_id_prefix, agent, thread),
            run_id=execution,
            namespace=config.namespace,
            task_queue=config.task_queue,
            workflow_type=AgentThreadWorkflow.__name__,
            status=WorkflowExecutionStatus.COMPLETED
            if closed
            else WorkflowExecutionStatus.RUNNING,
            close_time=1 if closed else None,
        )

    handle = Mock(
        run_id=execution,
        describe=AsyncMock(return_value=description()),
        query=AsyncMock(return_value=ThreadStateView(agent, thread, 0, 0, run, False)),
        execute_update=AsyncMock(return_value=True),
        cancel=AsyncMock(),
    )
    if closes:
        handle.describe.side_effect = [description(), description(True)]
        handle.cancel.side_effect = RPCError("closed", RPCStatusCode.NOT_FOUND, b"")
    return handle


def static_agents(agents: Mapping[str, AgentDefinition]) -> AgentResolver:
    async def resolve(agent_id: str, thread_id: str) -> AgentDefinition:
        return agents[agent_id]

    return resolve


@asynccontextmanager
async def running_runtime(
    context: ActivityContext,
    *replacements: Callable[..., Any],
    **options: Any,
) -> AsyncIterator[AgentRuntime]:
    """Run a local server with selected activity boundaries under test control."""
    activities = TemporalRuntimeActivities(context)
    by_name = {fn.__name__: fn for fn in replacements}
    config = TemporalRuntimeConfig(task_queue=uuid4().hex, **options)
    async with await WorkflowEnvironment.start_local() as env:
        async with Worker(
            env.client,
            task_queue=config.task_queue,
            workflows=[AgentThreadWorkflow],
            activities=[by_name.get(fn.__name__, fn) for fn in activities.all],
        ):
            yield AgentRuntime(client=env.client, stores=context.stores, config=config)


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


def lose_first_turn_heartbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model a lost worker while allowing its delayed Python task to reappear."""
    from temporalio import activity

    deliver = activity.heartbeat

    def heartbeat(*details: object) -> None:
        info = activity.info()
        if info.activity_type == "run_turn" and info.attempt == 1:
            return
        deliver(*details)

    monkeypatch.setattr(activity, "heartbeat", heartbeat)
