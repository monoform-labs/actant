"""Allocate transcript positions and publish ordered tool pairs under the thread lock."""

from collections.abc import Sequence

from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from actant.core import new_id
from actant.runtime.stores.postgres.conversion import tool_result_values
from actant.runtime.stores.postgres.group import chunks
from actant.runtime.stores.postgres.models import (
    ActantMessageModel,
    ActantMessagePartModel,
    ActantReceiptModel,
    ActantRunModel,
)
from actant.runtime.types.session import PartKind


def after_history(
    model: type[ActantMessageModel] | type[ActantRunModel], agent_id: str, thread_id: str
):
    """The owner lock serializes this read with every append."""
    return (
        select(func.coalesce(func.max(model.position), 0) + 1)
        .where(model.agent_id == agent_id, model.thread_id == thread_id)
        .scalar_subquery()
    )


async def next_position(
    session: AsyncSession, agent_id: str, thread_id: str, *, count: int = 1
) -> int:
    """Reserve consecutive positions and return the first, even after retention."""
    if count < 1:
        raise ValueError("empty transcript reservation")
    offset = count - 1
    model = ActantReceiptModel
    create = insert(model).values(
        agent_id=agent_id,
        thread_id=thread_id,
        kind="sequence",
        key="messages",
        position=after_history(ActantMessageModel, agent_id, thread_id) + offset,
        state="",
        data={},
        scope="",
    )
    statement = create.on_conflict_do_update(
        index_elements=["agent_id", "thread_id", "kind", "key"],
        set_={
            "position": case(
                (model.position < create.excluded.position - offset, create.excluded.position),
                else_=model.position + count,
            )
        },
    )
    return (await session.execute(statement.returning(model.position))).scalar_one() - offset


async def append_results(
    session: AsyncSession,
    agent_id: str,
    thread_id: str,
    turn_id: str,
    results: Sequence[tuple[str, str, object]],
) -> None:
    """Retain existing pairs, including those written by interrupted cancellation repair."""
    names = {key: name for key, name, _ in results}
    if len(names) != len(results):
        raise ValueError("duplicate tool result")
    m, p = ActantMessageModel, ActantMessagePartModel
    existing = set()
    for ids in chunks(list(names)):
        rows = await session.execute(
            select(p.tool_call_id, p.tool_name, m.turn_id)
            .join_from(p, m)
            .where(
                m.agent_id == agent_id,
                m.thread_id == thread_id,
                m.role == "tool",
                p.kind == PartKind.TOOL_RESULT.value,
                p.tool_call_id.in_(ids),
            )
        )
        for key, name, turn in rows:
            if key in existing or (turn, name) != (turn_id, names[key]):
                raise ValueError("tool result already paired with a different request")
            existing.add(key)
    missing = [row for row in results if row[0] not in existing]
    if not missing:
        return
    position = await next_position(session, agent_id, thread_id, count=len(missing))
    for batch in chunks(missing):
        headers = []
        parts = []
        for key, name, result in batch:
            message_id = new_id("msg")
            headers.append(
                dict(
                    message_id=message_id,
                    agent_id=agent_id,
                    thread_id=thread_id,
                    turn_id=turn_id,
                    role="tool",
                    position=position,
                    tag=f"tool:{name}",
                )
            )
            parts.append(tool_result_values(message_id, key, name, result))
            position += 1
        if session.get_bind().dialect.name == "postgresql":
            await session.execute(insert(m).values(headers))
            await session.execute(insert(p).values(parts))
        else:
            # Adapters may provide timestamps via before_insert.
            session.add_all(m(**header) for header in headers)
            session.add_all(p(**part) for part in parts)
            await session.flush()
