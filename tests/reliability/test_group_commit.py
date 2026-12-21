"""Only the owning execution can publish an entire parallel group."""

from dataclasses import replace

import pytest
from sqlalchemy import delete, event, select
from temporalio.testing import ActivityEnvironment
from worker_fixtures import context

from actant.runtime.stores.postgres import ActantMessageModel, SQLAlchemyRuntimeStores
from actant.runtime.temporal.activities import TemporalRuntimeActivities
from actant.runtime.temporal.types import StartRunInput, ToolGroupInput
from actant.tools.calls import ToolCallRecord, ToolCallStatus

GROUP = ToolGroupInput("a", "t", "r", "turn", "group", ["one", "two"])


async def ready(stores):
    acts = TemporalRuntimeActivities(context(stores))
    owner = ActivityEnvironment()
    await owner.run(acts.runs.start_run, StartRunInput("a", "t", "r", 3))
    for key in ["two", "one"]:
        await stores.tool_calls.save(
            ToolCallRecord(
                key, "group", "r", "a", "t", "turn", 1, "tool", {}, ToolCallStatus.RUNNING
            )
        )
        assert await stores.tool_calls.update_status(
            key, ToolCallStatus.COMPLETED, result={"result": key}
        )
    return acts.tools, owner


@pytest.mark.parametrize("legacy", [True, False])
async def test_a_group_write_rolls_back_before_retry(stores, monkeypatch, legacy):
    tools, worker = await ready(stores)
    group = "group" if legacy else GROUP
    append = type(stores.messages).append_tool_result

    async def fail(self, *args, **kwargs):
        if args[3] == "two":
            raise OSError("failed after one result")
        return await append(self, *args, **kwargs)

    if isinstance(stores, SQLAlchemyRuntimeStores):
        engine = stores.threads.session_factory.kw["bind"].sync_engine

        def fail_parts(conn, cursor, statement, params, ctx, many):
            if ctx.isinsert and ctx.compiled.statement.table.name == "actant_message_parts":
                raise OSError("failed after headers")

        event.listen(engine, "before_cursor_execute", fail_parts)
        try:
            with pytest.raises(OSError, match="failed after headers"):
                await worker.run(tools.finalize_tool_group, group)
        finally:
            event.remove(engine, "before_cursor_execute", fail_parts)
        async with stores.thread_transaction("a", "t") as tx:
            assert not await tx.receipts.get("sequence", "messages")
    else:
        with monkeypatch.context() as patch:
            patch.setattr(type(stores.messages), "append_tool_result", fail)
            with pytest.raises(OSError):
                await worker.run(tools.finalize_tool_group, group)
    assert not await stores.messages.list_for_thread("a", "t")
    await worker.run(tools.finalize_tool_group, group)
    await worker.run(tools.finalize_tool_group, group)
    assert [m.tool_call_id for m in await stores.messages.list_for_thread("a", "t")] == [
        "one",
        "two",
    ]


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("field", ["workflow_run_id", "task_queue", "namespace", "workflow_id"])
async def test_wrong_worker_cannot_append_saved_results(stores, legacy, field):
    tools, owner = await ready(stores)
    other = ActivityEnvironment()
    other.info = replace(owner.info, **{field: "wrong"})
    group = "group" if legacy else GROUP
    await other.run(tools.finalize_tool_group, group)
    assert not await stores.messages.list_for_thread("a", "t")
    await owner.run(tools.finalize_tool_group, group)
    assert len(await stores.messages.list_for_thread("a", "t")) == 2


@pytest.mark.parametrize("issue", ["missing", "duplicate", "wrong_turn", "wrong_name", "partial"])
async def test_group_cannot_replace_or_reassign_published_results(stores, issue):
    tools, worker = await ready(stores)
    group = GROUP
    if issue in {"missing", "duplicate"}:
        group = replace(GROUP, call_ids=["one"] if issue == "missing" else ["one", "two", "one"])
    else:
        await stores.messages.append_tool_result(
            "a",
            "t",
            "old" if issue == "wrong_turn" else "turn",
            "one",
            "other" if issue == "wrong_name" else "tool",
            {"result": "original"},
        )
    before = await stores.messages.list_for_thread("a", "t")
    if issue == "partial":
        await worker.run(tools.finalize_tool_group, group)
        await worker.run(tools.finalize_tool_group, group)
        rows = await stores.messages.list_for_thread("a", "t")
        assert [m.tool_call_id for m in rows] == ["one", "two"]
        assert rows[:1] == before
    else:
        with pytest.raises(ValueError):
            await worker.run(tools.finalize_tool_group, group)
        assert await stores.messages.list_for_thread("a", "t") == before


async def test_large_batch_survives_retention_and_a_later_append(stores):
    if not isinstance(stores, SQLAlchemyRuntimeStores):
        return
    messages = stores.messages
    await messages.append_user("a", "t", "old")
    old = await messages.append_user("a", "t", "pruned")
    m = ActantMessageModel
    async with messages.session_factory.begin() as session:
        await session.execute(delete(m).where(m.message_id == old.id))
    results = [(f"call{i}", "tool", {"result": i}) for i in range(205)]
    await messages.append_tool_results("a", "t", "turn", results)
    await messages.append_tool_results("a", "t", "turn", results)
    await messages.append_user("a", "t", "tail")
    rows = await messages.list_for_turn("a", "t", "turn")
    assert [row.tool_call_id for row in rows] == [key for key, _, _ in results]
    async with messages.session_factory.begin() as session:
        positions = await session.scalars(
            select(m.position).where(m.agent_id == "a", m.thread_id == "t").order_by(m.position)
        )
        assert list(positions) == [1, *range(3, 209)]
