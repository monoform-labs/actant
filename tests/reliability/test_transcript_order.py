"""Clock changes and a retained legacy prefix cannot reorder a new turn."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, update

from actant.infra.blocks import CompactionBlock
from actant.llm.messages import Message
from actant.runtime.stores.postgres import ActantMessageModel, SQLAlchemyRuntimeStores


def summary(text, keep):
    return CompactionBlock(
        summary=text,
        kept=keep,
        reason="tokens",
        tokens_before=10,
        tokens_after=1,
        images_before=0,
        images_after=0,
    )


async def test_order_follows_the_serialized_append_across_compaction(stores):
    messages = stores.messages
    first = await messages.append_user("a", "t", "kept")
    middle = await messages.append_compaction("a", "t", summary("old", [first.id]))
    future = datetime(2030, 1, 1, tzinfo=UTC)
    sql = isinstance(stores, SQLAlchemyRuntimeStores)
    m = ActantMessageModel
    if sql:
        async with messages.session_factory.begin() as session:
            for index, msg in enumerate([first, middle]):
                await session.execute(
                    update(m)
                    .where(m.message_id == msg.id)
                    .values(position=None, created_at=future + timedelta(seconds=index))
                )
    user = await messages.append_user("a", "t", "after", turn_id="turn")
    async with stores.thread_transaction("a", "t") as tx:
        answer = await tx.messages.append_assistant(
            "a", "t", "turn", Message(role="assistant", content="answer")
        )
        result = await tx.messages.append_tool_result(
            "a", "t", "turn", "call", "test", {"result": "ok"}
        )
    if sql:
        async with messages.session_factory.begin() as session:
            await session.execute(
                update(m)
                .where(m.position.is_not(None))
                .values(created_at=future - timedelta(days=1))
            )
    assert [r.id for r in await messages.list_for_model("a", "t")] == [
        first.id,
        middle.id,
        user.id,
        answer.id,
        result.id,
    ]
    new = await messages.append_compaction("a", "t", summary("new", [first.id]))
    with pytest.raises(RuntimeError):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.messages.append_user("a", "t", "abort")
            raise RuntimeError
    final = await messages.append_user("a", "t", "final", turn_id="turn")
    if sql:
        async with messages.session_factory.begin() as session:
            await session.execute(
                update(m)
                .where(m.message_id == final.id)
                .values(created_at=future - timedelta(days=100))
            )
            positions = list(
                await session.scalars(
                    select(m.position).where(m.position.is_not(None)).order_by(m.position)
                )
            )
            assert positions == [3, 4, 5, 6, 7]
    assert [r.id for r in await messages.list_for_thread("a", "t")] == [
        first.id,
        middle.id,
        user.id,
        answer.id,
        result.id,
        new.id,
        final.id,
    ]
    assert [r.id for r in await messages.list_for_turn("a", "t", "turn")] == [
        user.id,
        answer.id,
        result.id,
        final.id,
    ]
    assert [r.id for r in await messages.list_for_model("a", "t")] == [first.id, new.id, final.id]


@pytest.mark.parametrize("compact", [False, True])
async def test_identity_snapshot_follows_the_same_view_without_hydrating_assets(stores, compact):
    messages = stores.messages
    await messages.append_user("a", "t", "same")
    kept = await messages.append_user("a", "t", "same")
    await messages.append_user("other", "t", "foreign")
    async with stores.thread_transaction("a", "t") as tx:
        assert len(await tx.messages.context_ids("a", "t", compact=compact)) == 2
        await tx.messages.append_compaction("a", "t", summary("new", [kept.id]))
        await tx.messages.append_user("a", "t", "later")
        expected = (
            await tx.messages.list_for_model("a", "t")
            if compact
            else [m for m in await tx.messages.list_for_thread("a", "t") if m.kind == "message"]
        )
        assert await tx.messages.context_ids("a", "t", compact=compact) == [m.id for m in expected]


@pytest.mark.parametrize("stale", [False, True])
async def test_new_appends_cannot_hide_behind_a_restored_compaction(stores, stale):
    from sqlalchemy import delete
    from actant.runtime.stores.postgres.models import ActantReceiptModel

    for _ in range(2):
        await stores.messages.append_user("a", "t", "old")
    marker = await stores.messages.append_compaction("a", "t", summary("kept", []))
    m, r = ActantMessageModel, ActantReceiptModel
    if isinstance(stores, SQLAlchemyRuntimeStores):
        async with stores.messages.session_factory.begin() as session:
            await session.execute(delete(m).where(m.position < 3))
            change = update(r).values(position=1) if stale else delete(r)
            await session.execute(change.where(r.kind == "sequence", r.key == "messages"))
    else:
        del stores.messages._messages["a", "t"][:2]
    last = await stores.messages.append_user("a", "t", "new input")
    assert [m.id for m in await stores.messages.list_for_thread("a", "t")] == [marker.id, last.id]
    assert await stores.messages.context_ids("a", "t", compact=True) == [marker.id, last.id]
