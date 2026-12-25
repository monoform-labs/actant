"""Postgres-backed :class:`~actant.infra.sandbox.store.SandboxStore`: the ``actant_sandboxes``
table and its store. The table sits in the sandbox layer's own metadata; actant's migrations
create it alongside the runtime's tables."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, MetaData, Text, delete, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord, spec_from_json, spec_to_json


class SandboxBase(DeclarativeBase):
    pass


SANDBOX_METADATA: MetaData = SandboxBase.metadata


class ActantSandboxModel(SandboxBase):
    """A sandbox (:mod:`actant.infra.sandbox.store`): its backend's live id and its spec."""

    __tablename__ = "actant_sandboxes"

    sandbox_id: Mapped[str] = mapped_column(Text, primary_key=True)
    # NULL while its first sandbox is being opened.
    provider_id: Mapped[str | None] = mapped_column(Text)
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
            row = await session.get(ActantSandboxModel, sandbox_id)
            return None if row is None else _sandbox_record(row)

    async def reserve(self, sandbox_id: str, spec: SandboxSpec) -> SandboxRecord:
        S = ActantSandboxModel
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    insert(S)
                    .values(sandbox_id=sandbox_id, spec=spec_to_json(spec))
                    .on_conflict_do_nothing(index_elements=[S.sandbox_id])
                )
                held = select(S).where(S.sandbox_id == sandbox_id)
                row = await session.scalar(held)
        if row is None:
            raise KeyError(f"sandbox {sandbox_id} was closed while it was opened")
        return _sandbox_record(row)

    async def claim(
        self, sandbox_id: str, *, expected: str | None, provider_id: str, spec: SandboxSpec
    ) -> SandboxRecord | None:
        S = ActantSandboxModel
        async with self.session_factory() as session:
            async with session.begin():
                # The row lock makes a racing claim re-check ``expected`` after this commits.
                await session.execute(
                    update(S)
                    .where(S.sandbox_id == sandbox_id)
                    .where(S.provider_id.is_not_distinct_from(expected))
                    .values(
                        provider_id=provider_id,
                        spec=spec_to_json(spec),
                        updated_at=datetime.now(UTC),
                    )
                )
                row = await session.scalar(select(S).where(S.sandbox_id == sandbox_id))
                return None if row is None else _sandbox_record(row)

    async def forget(self, sandbox_id: str, *, provider_id: str | None) -> bool:
        S = ActantSandboxModel
        async with self.session_factory() as session:
            async with session.begin():
                gone = await session.scalar(
                    delete(S)
                    .where(S.sandbox_id == sandbox_id)
                    .where(S.provider_id.is_not_distinct_from(provider_id))
                    .returning(S.sandbox_id)
                )
                return gone is not None


def _sandbox_record(row: ActantSandboxModel) -> SandboxRecord:
    return SandboxRecord(row.sandbox_id, row.provider_id, spec_from_json(row.spec))


__all__ = ["SANDBOX_METADATA", "ActantSandboxModel", "SQLAlchemySandboxStore", "SandboxBase"]
