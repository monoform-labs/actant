"""Local Temporal worker and deterministic stand-ins for remote models."""

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

from actant import AgentDefinition
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.temporal.activities import (
    ActivityContext,
    TemporalRuntimeActivities,
)
from actant.runtime.temporal.workflow import AgentThreadWorkflow
from actant.tools import ToolRegistry
from runtime_fixtures import static_agents
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


async def wait(event):
    await asyncio.wait_for(event.wait(), 20)


def context(stores, model=None, tools=(), **kwargs):
    agent = AgentDefinition(
        id="a",
        name="a",
        persona="",
        llm=model or FakeLLM([FakeResponse(text="ok")]),
        tools=ToolRegistry(list(tools)),
    )
    return ActivityContext(stores=stores, resolve_agent=static_agents({"a": agent}), **kwargs)


class PausedModel(FakeLLM):
    def __init__(self, count=3):
        super().__init__([FakeResponse(text=f"reply {n}") for n in range(1, count + 1)])
        self.entered = [asyncio.Event() for _ in range(count)]
        self.release = [asyncio.Event() for _ in range(count)]

    async def complete(self, *args, **kwargs):
        index = len(self.calls)
        reply = await super().complete(*args, **kwargs)
        self.entered[index].set()
        await wait(self.release[index])
        return reply

    def release_all(self):
        for event in self.release:
            event.set()


async def transcript(stores):
    return [(m.role, m.content) for m in await stores.messages.list_for_thread("a", "t")]


@asynccontextmanager
async def worker(ctx, activity_timeouts=None, replace=(), **config_kwargs):
    activities = TemporalRuntimeActivities(ctx)
    replacements = {fn.__name__: fn for fn in replace}
    if activity_timeouts is not None:
        config_kwargs["activity_timeouts"] = activity_timeouts
    config = TemporalRuntimeConfig(task_queue=uuid4().hex, **config_kwargs)
    async with await WorkflowEnvironment.start_local() as env:
        async with Worker(
            env.client,
            task_queue=config.task_queue,
            workflows=[AgentThreadWorkflow],
            activities=[replacements.get(fn.__name__, fn) for fn in activities.all],
        ):
            runtime = AgentRuntime(client=env.client, stores=ctx.stores, config=config)

            async def send(message):
                workflow_id = await runtime.send_message("a", "t", message)
                handle = env.client.get_workflow_handle(workflow_id)
                description = await handle.describe()
                return env.client.get_workflow_handle(workflow_id, run_id=description.run_id)

            yield runtime, send
