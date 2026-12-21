"""An execution retry contract covers the tool, never an unrelated artifact sink."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from temporalio.testing import ActivityEnvironment
from test_execution_race import setup
from test_interrupted_effects import start_stop
from worker_fixtures import wait

from actant import tool
from actant.infra.sandbox.base import ArtifactRef
from actant.runtime import effects
from actant.runtime.temporal.types import ExecuteInput
from actant.tools.base import ToolResult
from actant.tools.calls import ToolCallStatus


async def publishing(stores, monkeypatch):
    called = []

    @tool(retry_safe=True)
    async def report() -> ToolResult:
        """Write a pair of deliverables."""
        called.append("report")
        return ToolResult.ok("done", terminal=True, deliverables=["one.txt", "two.txt"])

    ctx, tools, _, record = await setup(stores, report, ToolCallStatus.RUNNING)
    sandbox, sink = AsyncMock(), AsyncMock()
    sandbox.read.return_value = b"bytes"
    sink.save.side_effect = saved
    opening = AsyncMock(return_value=(sandbox, None))
    monkeypatch.setattr(ctx, "borrow_sandbox", opening)
    ctx.artifact_sink = sink
    return tools, record, opening, sandbox, sink, called


def saved(thread, name, data, mime):
    return ArtifactRef(name, "mem://" + name, mime, len(data))


async def check_unknown(stores, record):
    updated = await stores.tool_calls.get(record.id)
    assert updated.status == ToolCallStatus.FAILED
    assert updated.result["metadata"]["effect"] == "unresolved"
    assert updated.result["metadata"]["operation_id"] == effects.operation_id(record)
    assert "artifacts" not in updated.result["metadata"]
    async with stores.thread_transaction("a", "t") as tx:
        assert await effects.unresolved(tx, record.run_id) == (record.id,)


async def test_retry_during_a_save_cannot_reopen_the_publisher(stores, monkeypatch):
    tools, record, _, sandbox, sink, called = await publishing(stores, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold(*args):
        if sink.save.await_count == 1:
            entered.set()
            await wait(release)
        return saved(*args)

    sink.save.side_effect = hold
    payload = ExecuteInput("a", "t", "run", record.id)
    first = asyncio.create_task(tools.execute_tool(payload))
    try:
        await wait(entered)
        env = ActivityEnvironment()
        env.info = replace(env.info, attempt=2)
        again = await env.run(tools.execute_tool, payload)
    finally:
        release.set()
        previous = await first
    assert called == ["report"]
    assert sandbox.read.await_count == sink.save.await_count == 1
    assert previous == again and not previous.terminal
    await check_unknown(stores, record)


@pytest.mark.parametrize("pause", ["open", "first_read", "first_save", "second_read"])
async def test_stop_blocks_the_remainder_of_publication(stores, monkeypatch, pause):
    tools, record, opening, sandbox, sink, _ = await publishing(stores, monkeypatch)

    async def open_sandbox(*args, **kwargs):
        if pause == "open":
            await start_stop(stores)
        return sandbox, None

    async def read(path):
        if (pause, path) in [("first_read", "one.txt"), ("second_read", "two.txt")]:
            await start_stop(stores)
        return b"bytes"

    async def save(*args):
        if pause == "first_save" and sink.save.await_count == 1:
            await start_stop(stores)
        return saved(*args)

    opening.side_effect, sandbox.read.side_effect, sink.save.side_effect = open_sandbox, read, save
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert result.status == "failed" and not result.terminal
    assert (
        sandbox.read.await_count
        == {"open": 0, "first_read": 1, "first_save": 1, "second_read": 2}[pause]
    )
    assert sink.save.await_count == int(pause in {"first_save", "second_read"})
    if sink.save.await_count:
        await check_unknown(stores, record)


@pytest.mark.parametrize("missing", ["one.txt", "two.txt", None])
async def test_partial_files_survive_for_review(stores, monkeypatch, missing):
    tools, record, _, sandbox, sink, _ = await publishing(stores, monkeypatch)

    async def read(path):
        if path == missing:
            raise FileNotFoundError()
        return b"bytes"

    sandbox.read.side_effect = read
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert result.terminal == (missing is None)
    assert sink.save.await_count == {"one.txt": 0, "two.txt": 1, None: 2}[missing]
    if missing == "two.txt":
        await check_unknown(stores, record)
    else:
        async with stores.thread_transaction("a", "t") as tx:
            assert not await effects.unresolved(tx, record.run_id)
            effect = await effects.lookup(tx, record.id)
            assert effect and effect.state == ("failed" if missing else "completed")


async def test_each_sink_observes_a_durable_intent_before_dispatch(stores, monkeypatch):
    from hashlib import sha256

    tools, record, _, _, sink, _ = await publishing(stores, monkeypatch)
    seen = []

    async def save(thread, name, data, mime):
        seen.append(effects.SaveIntent(name, len(data), mime, sha256(data).hexdigest()))
        async with stores.thread_transaction("a", "t") as tx:
            current = await effects.lookup(tx, record.id)
            assert current and not current.retry_safe
            assert current.publication == tuple(seen)
        if len(seen) == 2:
            raise TimeoutError("response lost")
        return saved(thread, name, data, mime)

    sink.save.side_effect = save
    result = await tools.execute_tool(ExecuteInput("a", "t", "run", record.id))
    assert result.status == "failed" and len(seen) == 2
    await check_unknown(stores, record)
    async with stores.thread_transaction("a", "t") as tx:
        current = await effects.lookup(tx, record.id)
        assert current and current.publication == tuple(seen)


@pytest.mark.parametrize("old", ["invoking", "missing", "local"])
async def test_a_retry_without_publication_history_cannot_start_a_save(stores, monkeypatch, old):
    from actant.runtime.temporal.binding import local_driver
    from test_effect_claims import claim

    tools, record, _, _, sink, _ = await publishing(stores, monkeypatch)
    if old == "invoking":
        owned = await claim(stores, record, safe=True)
        assert owned and await effects.begin(stores, record, owned)
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("effect", record.id)
            assert row
            await tx.receipts.put(
                replace(row, data={k: v for k, v in row.data.items() if k != "publication"})
            )

    async def run():
        payload = ExecuteInput("a", "t", "run", record.id)
        if old == "local":
            with local_driver():
                return await tools.execute_tool(payload)
        return await tools.execute_tool(payload)

    env = ActivityEnvironment()
    env.info = replace(env.info, attempt=2)
    result = await env.run(run)
    assert result.status == "failed" and not result.terminal
    sink.save.assert_not_awaited()
    if old != "local":
        await check_unknown(stores, record)
