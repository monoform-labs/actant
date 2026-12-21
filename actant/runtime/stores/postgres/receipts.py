"""Conditional receipt changes inside a locked PostgreSQL writer."""

from collections.abc import Sequence

from sqlalchemy import BigInteger, Double, Text, column, func, literal, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession

from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.stores.postgres.models import ActantReceiptModel
from actant.runtime.stores.scope import Identity


async def update_batch(
    session: AsyncSession, owner: Identity, changes: Sequence[tuple[Receipt, Receipt]]
) -> None:
    # One JSON parameter keeps the SQL shape fixed for different batch sizes. Limit
    # the extra serialization working set, retaining one commit point for all chunks.
    for start in range(0, len(changes), 512):
        batch = changes[start : start + 512]
        records = [
            dict(
                kind=old.kind,
                key=old.key,
                position=old.position,
                scope=old.scope,
                prior_state=old.state,
                prior_data=old.data,
                prior_due=old.ready_at,
                state=new.state,
                data=new.data,
                ready_at=new.ready_at,
            )
            for old, new in batch
        ]
        source = (
            func.jsonb_to_recordset(literal(records, type_=JSONB))
            .table_valued(
                column("kind", Text),
                column("key", Text),
                column("position", BigInteger),
                column("scope", Text),
                column("prior_state", Text),
                column("prior_data", JSONB),
                column("prior_due", Double),
                column("state", Text),
                column("data", JSONB),
                column("ready_at", Double),
            )
            .render_derived(name="changes", with_types=True)
        )
        c = source.c
        m = ActantReceiptModel
        result = await session.execute(
            update(m)
            .where(
                m.agent_id == owner[0],
                m.thread_id == owner[1],
                m.kind == c.kind,
                m.key == c.key,
                m.position == c.position,
                m.scope == c.scope,
                m.state == c.prior_state,
                m.data == c.prior_data,
                m.ready_at.is_not_distinct_from(c.prior_due),
            )
            .values(state=c.state, data=c.data, ready_at=c.ready_at)
            .returning(m.kind, m.key)
            .execution_options(synchronize_session=False)
        )
        matched = result.all()
        if len(matched) != len(batch) or set(matched) != {(old.kind, old.key) for old, _ in batch}:
            raise ValueError("receipts changed during batch update")
