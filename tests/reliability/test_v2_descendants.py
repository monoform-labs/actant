"""Drive public cancellation against live child workflows on a local Temporal server."""

import asyncio
from dataclasses import replace

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.types.threads import ThreadStatus
from runtime_fixtures import static_agents
from worker_fixtures import PausedModel, context, wait, worker


async def test_finishing_child_cannot_hide_active_grandchild(stores, monkeypatch):
    model = PausedModel()
    model.release[0].set()
    ctx = context(stores, model)
    async with worker(ctx) as (runtime, _):

        async def start(name, parent=None):
            wf = await runtime.send_message("a", name, "start", parent_thread_id=parent)
            return runtime.client.get_workflow_handle(wf)

        root = await start("root")
        await asyncio.wait_for(root.result(), 10)
        child = await start("child", "root")
        await wait(model.entered[1])
        grandchild = await start("grandchild", "child")
        await wait(model.entered[2])
        original = stores.threads.list_children

        async def selected(name):
            rows = await original(name)
            if name == "root" and not model.release[1].is_set():
                assert rows[0].status == ThreadStatus.ACTIVE
                model.release[1].set()
                assert await asyncio.wait_for(child.result(), 10) == "stopped"
                assert (await stores.threads.get("a", "child")).status == ThreadStatus.IDLE
            return rows

        monkeypatch.setattr(stores.threads, "list_children", selected)
        try:
            await asyncio.wait_for(runtime.cancel_thread("a", "root"), 15)
            grand = await stores.threads.get("a", "grandchild")
            assert grand.status == ThreadStatus.CANCELLED
        finally:
            model.release_all()
            await asyncio.wait_for(asyncio.gather(grandchild.result(), return_exceptions=True), 10)


async def test_same_child_name_different_agents(stores):
    original = context(stores, FakeLLM([FakeResponse(text="ok")]))
    agent = await original.agent("a", "root")
    children = {k: PausedModel() for k in ("b", "c")}
    original.resolve_agent = static_agents(
        {"a": agent, **{k: replace(agent, id=k, llm=m) for k, m in children.items()}}
    )
    async with worker(original) as (runtime, _):
        wf = await runtime.send_message("a", "root", "start")
        await asyncio.wait_for(runtime.client.get_workflow_handle(wf).result(), 10)
        handles = []
        try:
            for key, model in children.items():
                wf = await runtime.send_message(key, "shared", "work", parent_thread_id="root")
                handles.append(runtime.client.get_workflow_handle(wf))
                await wait(model.entered[0])
            await asyncio.wait_for(runtime.cancel_thread("a", "root"), 15)
            state = [(await stores.threads.get(key, "shared")).status.value for key in children]
            assert state == ["cancelled", "cancelled"]
        finally:
            for model in children.values():
                model.release_all()
            await asyncio.wait_for(
                asyncio.gather(*(h.result() for h in handles), return_exceptions=True), 10
            )


async def test_unverified_legacy_child_is_visible_on_the_stop_receipt(stores):
    from actant.runtime import CancellationState

    async with worker(context(stores)) as (runtime, send):
        root = await send("first")
        await asyncio.wait_for(root.result(), 10)
        await stores.threads.get_or_create("other", "t")
        child = await stores.threads.get_or_create("b", "child")
        child.parent_thread_id, child.active_run_id = "t", "legacy"
        child.status = ThreadStatus.ACTIVE
        await stores.threads.update(child)
        stop = await runtime.cancel_thread("a", "t", operation_id="stop")
        assert stop.state == CancellationState.UNRESOLVED
        assert stop.acknowledged and not stop.descendants_complete
        assert stop.reason == "descendant cleanup incomplete"
        assert await stores.threads.get("b", "child") == child
        assert (await runtime.cancel_thread("a", "t", operation_id="stop")) == stop
