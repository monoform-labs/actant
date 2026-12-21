"""Global IDs can cross independently ordered thread locks."""

import asyncio
from dataclasses import replace

import pytest

from actant.llm.messages import Message
from actant.runtime.interfaces.stores import RunIdReserved
from actant.runtime.stores import SQLAlchemyRuntimeStores
from actant.tools.calls import ToolCallRecord


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("operation", ["run", "call", "assistant"])
async def test_a_task_never_waits_on_its_own_uncommitted_id(stores, direct, operation):
    a, b = ("a", "one"), ("b", "two")
    call = ToolCallRecord("shared", "group", "run", *a, "turn", 1, "echo", {})
    competing = replace(call, agent_id=b[0], thread_id=b[1])

    async def contend(writer):
        if operation == "run":
            await writer.runs.create(*b, run_id="shared", max_turns=2)
        elif operation == "call":
            assert not await writer.tool_calls.insert_if_absent(competing)
        else:
            await writer.messages.append_assistant_with_tool_calls(
                *b, "turn", Message(role="assistant", content="duplicate"), [competing]
            )

    async with stores.thread_transaction(*a) as tx:
        await tx.runs.create(*a, run_id="shared", max_turns=1)
        await tx.tool_calls.save(call)
        async with asyncio.timeout(1):
            try:
                if direct:
                    await contend(stores)
                else:
                    async with stores.thread_transaction(*b) as inner:
                        await contend(inner)
            except RunIdReserved:
                assert operation == "run"
            except ValueError as exc:
                assert operation == "assistant" and "in use" in str(exc)
            except RuntimeError as exc:
                assert "thread_transactions" in str(exc)
                assert isinstance(stores, SQLAlchemyRuntimeStores)
            else:
                assert operation == "call"
    assert (await stores.runs.get("shared")).agent_id == a[0]
    assert (await stores.tool_calls.get("shared")).agent_id == a[0]
    assert not await stores.messages.list_for_thread(*b)


async def test_only_other_sessions_pending_inserts_in_one_namespace_can_conflict(stores):
    a, b = ("a", "first"), ("b", "second")
    existing = ToolCallRecord("first", "g", "r", *a, "turn", 1, "task", {})
    await stores.tool_calls.save(existing)
    async with stores.thread_transactions([a, b]) as group:
        await group[a].runs.create(*a, run_id="shared", max_turns=1)
        assert await group[b].tool_calls.insert_if_absent(
            replace(existing, id="shared", agent_id=b[0], thread_id=b[1])
        )
        assert not await group[a].tool_calls.insert_if_absent(replace(existing, id="shared"))

    async with stores.thread_transaction(*a) as tx:
        assert not await tx.tool_calls.insert_if_absent(existing)
        if isinstance(stores, SQLAlchemyRuntimeStores) and (
            stores.threads.session_factory.kw["bind"].dialect.name == "sqlite"
        ):
            return
        await tx.runs.create(*a, run_id="fresh", max_turns=1)
        async with stores.thread_transaction(*b) as inner:
            assert not await inner.tool_calls.insert_if_absent(
                replace(existing, agent_id=b[0], thread_id=b[1])
            )
            assert await inner.tool_calls.insert_if_absent(
                replace(existing, id="fresh", agent_id=b[0], thread_id=b[1])
            )
    assert (await stores.tool_calls.get("fresh")).agent_id == b[0]
