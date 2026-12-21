"""Postgres-backed :class:`~actant.infra.sandbox.store.SandboxStore`: the ``actant_sandboxes``
table and its store. The table sits in the sandbox layer's own metadata; actant's migrations
create it alongside the runtime's tables."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import DateTime, MetaData, Text, cast, delete, false, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord, spec_from_json, spec_to_json, spec_key


class SandboxBase(DeclarativeBase):
    pass


SANDBOX_METADATA: MetaData = SandboxBase.metadata


class ActantSandboxModel(SandboxBase):
    """A sandbox (:mod:`actant.infra.sandbox.store`): its backend's live id and its spec."""

    __tablename__ = "actant_sandboxes"

    sandbox_id: Mapped[str] = mapped_column(Text, primary_key=True)
    provider_id: Mapped[str] = mapped_column(Text, nullable=False)
    owner_id: Mapped[str | None] = mapped_column(Text)
    lease_id: Mapped[str | None] = mapped_column(Text)
    transition: Mapped[str | None] = mapped_column(Text)
    spec: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SQLAlchemySandboxStore:
    """``actant.infra.sandbox.store.SandboxStore`` over ``actant_sandboxes``."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def get(self, sandbox_id: str) -> SandboxRecord | None:
        async with self.session_factory() as session:
            return _sandbox_record(await session.get(ActantSandboxModel, sandbox_id))

    async def exchange(self, expected: SandboxRecord | None, new: SandboxRecord) -> bool:
        if not new.lease_id or (expected and expected.sandbox_id != new.sandbox_id):
            raise ValueError("exchange requires a lease for the same sandbox")
        model = ActantSandboxModel
        values = dict(
            provider_id=new.provider_id,
            spec=spec_to_json(new.spec),
            owner_id=new.owner_id,
            lease_id=new.lease_id,
            transition=new.transition,
        )
        async with self.session_factory.begin() as session:
            if expected is None:
                statement = (
                    insert(model)
                    .values(sandbox_id=new.sandbox_id, **values)
                    .on_conflict_do_nothing(index_elements=[model.sandbox_id])
                )
            else:
                statement = (
                    update(model)
                    .where(await _matches(session, expected))
                    .values(**values, updated_at=datetime.now(UTC))
                )
            return await session.scalar(statement.returning(model.sandbox_id)) is not None

    async def forget_if(self, expected: SandboxRecord) -> bool:
        model = ActantSandboxModel
        async with self.session_factory.begin() as session:
            return (
                await session.scalar(
                    delete(model)
                    .where(await _matches(session, expected))
                    .returning(model.sandbox_id)
                )
                is not None
            )

    async def claim(
        self, sandbox_id: str, *, expected: str | None, provider_id: str, spec: SandboxSpec
    ) -> SandboxRecord | None:
        values = {"provider_id": provider_id, "spec": spec_to_json(spec), "lease_id": uuid4().hex}
        row = ActantSandboxModel.sandbox_id == sandbox_id
        async with self.session_factory() as session:
            async with session.begin():
                if expected is None:
                    await session.execute(
                        insert(ActantSandboxModel)
                        .values(sandbox_id=sandbox_id, **values)
                        .on_conflict_do_nothing(index_elements=[ActantSandboxModel.sandbox_id])
                    )
                else:
                    # The row lock makes a racing claim re-check ``expected`` after this commits.
                    await session.execute(
                        update(ActantSandboxModel)
                        .where(
                            row,
                            ActantSandboxModel.provider_id == expected,
                            ActantSandboxModel.owner_id.is_(None),
                            ActantSandboxModel.transition.is_(None),
                        )
                        .values(**values, updated_at=datetime.now(UTC))
                    )
                found = await session.execute(select(ActantSandboxModel).where(row))
                return _sandbox_record(found.scalar_one_or_none())

    async def forget(self, sandbox_id: str) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(ActantSandboxModel).where(
                        ActantSandboxModel.sandbox_id == sandbox_id,
                        ActantSandboxModel.owner_id.is_(None),
                        ActantSandboxModel.transition.is_(None),
                    )
                )


async def _matches(session: AsyncSession, record: SandboxRecord):
    model = ActantSandboxModel
    # Older rows omit fields whose defaults the reader fills in. Decode the
    # original first, then require the same exact wire value in the final CAS.
    # This works with both PostgreSQL JSONB and a local SQLite JSON column.
    wire = cast(model.spec, Text)
    raw = await session.scalar(select(wire).where(model.sandbox_id == record.sandbox_id))
    if raw is None:
        return false()
    data = json.loads(raw)
    if data.keys() - spec_to_json(record.spec).keys() or spec_key(
        spec_from_json(data)
    ) != spec_key(record.spec):
        return false()
    return (
        (model.sandbox_id == record.sandbox_id)
        & (wire == raw)
        & (model.provider_id == record.provider_id)
        & (model.owner_id == record.owner_id)
        & (model.lease_id == record.lease_id)
        & (model.transition == record.transition)
    )


def _sandbox_record(row: ActantSandboxModel | None) -> SandboxRecord | None:
    if row is None:
        return None
    return SandboxRecord(
        row.sandbox_id,
        row.provider_id,
        spec_from_json(row.spec),
        row.owner_id,
        row.lease_id,
        row.transition,
    )


__all__ = ["SANDBOX_METADATA", "ActantSandboxModel", "SQLAlchemySandboxStore", "SandboxBase"]
