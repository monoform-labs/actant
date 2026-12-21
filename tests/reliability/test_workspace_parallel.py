"""Independent borrows can return distinct handles for the same allocation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import pytest
from worker_fixtures import wait
from test_workspace_tool import workspace_call
from actant.runtime.temporal.types import AdmitInput


@pytest.mark.parametrize("external", [True, False])
@pytest.mark.parametrize("replacement", [True, False])
async def test_a_second_cache_fill_cannot_invalidate_the_first_borrower(
    stores, external, monkeypatch, replacement
):
    ctx, agent, acts, _, invoked = await workspace_call(stores, False, external=external)
    assert (await acts.tools.admit_tool(AdmitInput("a", "t", "run", "call"))).decision == "execute"
    registry = ctx.sandboxes
    assert registry
    key = "shared" if external else "t"
    record = await stores.sandboxes.get(key)
    assert record
    provider = registry.provider("test")
    registry.discard(record)
    monkeypatch.setattr(
        provider, "attach", AsyncMock(side_effect=lambda *args: SimpleNamespace(id="box"))
    )
    monkeypatch.setattr("actant.infra.sandbox.registry.VERIFIED_FOR_S", 0)
    thread = await stores.threads.get("a", "t")
    original = ctx.borrow_sandbox
    entered, done = asyncio.Event(), asyncio.Event()

    async def interleave(*args, **kwargs):
        result = await original(*args, **kwargs)
        entered.set()
        await wait(done)
        return result

    monkeypatch.setattr(ctx, "borrow_sandbox", interleave)
    from test_workspace_binding import invoke

    executing = asyncio.create_task(invoke(acts, False))
    try:
        await wait(entered)
        second = await original(agent, thread, run_id="run")
        assert second.handle.id == "box"
        if replacement:
            from dataclasses import replace

            assert await stores.sandboxes.exchange(record, replace(record, lease_id="next"))
    finally:
        done.set()
    assert (await executing).status == ("failed" if replacement else "completed")
    assert invoked == ([] if replacement else ["box"])
