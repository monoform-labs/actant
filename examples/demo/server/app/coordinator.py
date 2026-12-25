"""Application-owned agent construction. The runtime delegates; DemoEvents routes live events
by the stored parent links."""

from __future__ import annotations

import asyncio
from temporalio.client import Client
import os
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from actant.agents import AgentDefinition
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.stores.postgres import SQLAlchemyRuntimeStores
from actant.runtime.types.threads import AgentThread
from actant.tools.subagents import Subagent, subagent_tools

from app.agents import (
    AGENT_ID,
    RESEARCHER_AGENT_ID,
    SUMMARIZER_AGENT_ID,
    build_main_agent,
    build_researcher_agent,
    build_summarizer_agent,
)
from app.llm import build_llm
from app.events import DemoEvents, EventBroker
from app.database import migrate


DEFAULT_DATABASE_URL = "postgresql+asyncpg://actant:actant@localhost:55435/actant_demo"


class _DemoStores(SQLAlchemyRuntimeStores):
    """Composite of actant stores keyed off one shared Postgres
    session factory, plus an in-process event publisher (the demo
    runs server + worker in one process). For multi-process deploys
    you'd swap in a Redis or NATS publisher."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        super().__init__(session_factory)
        self.publisher = EventBroker()


class DemoCoordinator:
    """Composes actant primitives + demo policy into one object."""

    def __init__(
        self,
        stores: _DemoStores,
        runtime: AgentRuntime,
        main_agent: AgentDefinition,
        worker_task: asyncio.Task[None],
        engine: object,
        model_id: str,
    ) -> None:
        self.stores = stores
        self.runtime = runtime
        self.main_agent = main_agent
        self.worker_task = worker_task
        self.engine = engine
        self.model_id = model_id

    async def _thread_row(self, thread_id: str) -> AgentThread | None:
        """The durable row for a thread, whichever demo agent owns it.

        The stores are keyed by (agent_id, thread_id) and the demo has
        three agents, so "which agent owns this thread" is three misses
        at worst."""
        for agent_id in (AGENT_ID, RESEARCHER_AGENT_ID, SUMMARIZER_AGENT_ID):
            try:
                return await self.stores.threads.get(agent_id, thread_id)
            except KeyError:
                continue
        return None

    async def agent_id_for(self, thread_id: str) -> str:
        """Which agent owns a thread, read from the durable projection.

        Guessing the top-level agent for a sub-thread starts a phantom workflow under the main
        agent bearing the sub-thread's id."""
        thread = await self._thread_row(thread_id)
        return thread.agent_id if thread is not None else AGENT_ID

    # ─── Resolve flows ──────────────────────────────────────────────

    async def resolve_user_deferred(
        self,
        *,
        thread_id: str,
        tool_call_id: str,
        approved: bool | None = None,
        answer: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        """User-driven resolve (DeferredPanel POST). Single entry point.

        Derives ``agent_id`` from the thread row: if ``thread_id`` is a
        sub-thread, the wait belongs to the sub-agent (e.g. researcher's
        ask_user); otherwise it's a main-thread wait.

        Funneled through `resolve_tool_call`, which durably signals the
        owning thread workflow."""
        # The resolve restarts the thread, so its events need somewhere
        # to route, same as `send`.
        await self.runtime.resolve_tool_call(
            await self.agent_id_for(thread_id),
            thread_id,
            tool_call_id,
            approved=approved,
            answer=answer,
            payload=payload,
        )

    # ─── Shutdown ───────────────────────────────────────────────────

    async def shutdown(self) -> None:
        self.worker_task.cancel()
        try:
            await self.worker_task
        except (asyncio.CancelledError, Exception):
            pass
        dispose = getattr(self.engine, "dispose", None)
        if dispose is not None:
            await dispose()


async def build_coordinator() -> DemoCoordinator:
    """Wires everything together. Call once at server startup."""
    database_url = os.getenv("ACTANT_DEMO_DATABASE_URL", DEFAULT_DATABASE_URL)
    engine = create_async_engine(database_url, future=True)
    try:
        await migrate(engine)
    except BaseException:
        await engine.dispose()
        raise
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    stores = _DemoStores(session_factory)

    llm, model_id = build_llm()

    main_agent = build_main_agent(
        llm,
        subagent_tools(
            [
                Subagent(RESEARCHER_AGENT_ID, "Fetches URLs and asks clarifying questions."),
                Subagent(
                    SUMMARIZER_AGENT_ID,
                    "Condenses text or research notes into a compact summary.",
                ),
            ]
        ),
    )
    researcher = build_researcher_agent(llm)
    summarizer = build_summarizer_agent(llm)
    agents = {
        main_agent.id: main_agent,
        researcher.id: researcher,
        summarizer.id: summarizer,
    }
    temporal_address = os.getenv("ACTANT_TEMPORAL_ADDRESS", "localhost:27233")
    temporal_config = TemporalRuntimeConfig(address=temporal_address)
    client = await Client.connect(temporal_address, namespace=temporal_config.namespace)

    async def resolve_agent(agent_id: str, thread_id: str) -> AgentDefinition:
        return agents[agent_id]

    runtime = AgentRuntime(
        client=client,
        stores=stores,
        config=temporal_config,
        resolve_agent=resolve_agent,
        event_sink=DemoEvents(stores.threads, stores.publisher, list(agents)),
        event_source=stores.publisher,
    )
    worker_task = asyncio.create_task(runtime.run_worker(), name="actant-demo-worker")

    return DemoCoordinator(
        stores=stores,
        runtime=runtime,
        main_agent=agents[AGENT_ID],
        worker_task=worker_task,
        engine=engine,
        model_id=model_id,
    )
