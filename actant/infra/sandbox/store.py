"""Where a sandbox is recorded: its id, its backend's live id and the spec it was opened with.

A sandbox's id is an opaque string its owner picks (a scene's own id, a thread id). The
record outlives any one process, so every worker reaches the same sandbox by its id, and
one its backend reclaimed is reopened from the spec recorded with it.

This module is part of :mod:`actant.infra.sandbox`, which the agent runtime depends on and never
the reverse: it imports nothing from actant's runtime.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel

from actant.infra.sandbox.base import Location, Mount, Restore, SandboxSpec
from actant.infra.sandbox.protocol import ServiceConfig


@dataclass(frozen=True)
class SandboxRecord:
    """A sandbox: its backend's id for the live one (``provider_id``), and the spec it is
    reopened with when that one is gone."""

    sandbox_id: str
    provider_id: str
    #: Without its ``image``: not data, and the backend's to supply (see :func:`spec_to_json`).
    spec: SandboxSpec
    # Legacy records and application-owned sandboxes have no runtime owner.
    owner_id: str | None = None
    lease_id: str | None = None
    transition: str | None = None

    def same_lease(self, other: SandboxRecord) -> bool:
        """A reused backend ID alone cannot identify an allocation."""
        return (
            self.sandbox_id == other.sandbox_id
            and self.provider_id == other.provider_id
            and self.owner_id == other.owner_id
            and self.lease_id == other.lease_id
            and self.transition == other.transition
            and spec_key(self.spec) == spec_key(other.spec)
        )


class SandboxStore(Protocol):
    """The records of sandboxes by id. Every write is a compare-and-set on the backend's id,
    so two workers that each opened a sandbox for one id agree on one."""

    async def get(self, sandbox_id: str) -> SandboxRecord | None: ...

    async def exchange(self, expected: SandboxRecord | None, new: SandboxRecord) -> bool:
        """Create or update a mapping only while the observed lease still owns it."""
        ...

    async def forget_if(self, expected: SandboxRecord) -> bool:
        """Delete the exact mapping, leaving any successor intact."""
        ...

    async def claim(
        self, sandbox_id: str, *, expected: str | None, provider_id: str, spec: SandboxSpec
    ) -> SandboxRecord | None:
        """Record ``provider_id`` and ``spec`` for ``sandbox_id`` if it still holds
        ``expected`` (``None``: no record yet); return its record after, ``None`` when it
        has none."""
        ...

    async def forget(self, sandbox_id: str) -> None:
        """The sandbox's record removed; an id with none is left as it is."""
        ...


def spec_to_json(spec: SandboxSpec) -> dict[str, Any]:
    """The spec as JSON, less ``image``: a backend object (a ``modal.Image``), not data.

    Everything else is recorded as it is, ``env`` included: a secret belongs in
    ``secrets`` (backend secret names) or the provider's own configuration, not here.
    """

    data = {f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "image"}
    return json.loads(json.dumps(data, default=_plain))


def spec_from_json(data: Mapping[str, Any]) -> SandboxSpec:
    """A spec :func:`spec_to_json` wrote. A field this actant does not know is dropped."""

    known = {f.name for f in fields(SandboxSpec)} - {"image"}
    args: dict[str, Any] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in known
    }
    args["restore"] = tuple(
        Restore(Location(**r["source"]), r["path"], r["push"]) for r in args.get("restore", ())
    )
    args["mounts"] = tuple(
        Mount(Location(**m["source"]), m["path"]) for m in args.get("mounts", ())
    )
    args["services"] = {
        name: path if isinstance(path, str) else ServiceConfig.model_validate(path)
        for name, path in args.get("services", {}).items()
    }
    return SandboxSpec(**args)


def _preserved(raw: object, encoded: object) -> bool:
    """Older specifications may omit defaults. No supplied value may be lost or coerced."""
    if isinstance(raw, dict) and isinstance(encoded, dict):
        return all(k in encoded and _preserved(v, encoded[k]) for k, v in raw.items())
    if isinstance(raw, list) and isinstance(encoded, list):
        return len(raw) == len(encoded) and all(
            _preserved(v, w) for v, w in zip(raw, encoded, strict=True)
        )
    return type(raw) is type(encoded) and raw == encoded


def stored_spec(data: Mapping[str, Any]) -> SandboxSpec:
    """A durable allocation must be readable in full before attaching or mutating it."""
    try:
        spec = spec_from_json(data)
        if _preserved(data, spec_to_json(spec)):
            return spec
    except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
        pass
    raise ValueError("unsupported stored sandbox specification")


def spec_key(spec: SandboxSpec) -> str:
    """Retain wire types. Plain dictionary equality considers 1 equal to True."""
    return json.dumps(spec_to_json(spec), sort_keys=True, allow_nan=False)


def snapshot(spec: SandboxSpec) -> SandboxSpec:
    """Copy the durable configuration while retaining the opaque provider image."""
    return replace(spec_from_json(spec_to_json(spec)), image=spec.image)


def _stored(record: SandboxRecord) -> SandboxRecord:
    return replace(record, spec=spec_from_json(spec_to_json(record.spec)))


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"a sandbox spec holds JSON values, not {type(value).__name__}")


class InMemorySandboxStore:
    """``SandboxStore`` for tests and local runs. A spec is kept as a database keeps it:
    without its image."""

    def __init__(self) -> None:
        self._records: dict[str, SandboxRecord] = {}

    async def get(self, sandbox_id: str) -> SandboxRecord | None:
        record = self._records.get(sandbox_id)
        return _stored(record) if record else None

    async def exchange(self, expected: SandboxRecord | None, new: SandboxRecord) -> bool:
        if not new.lease_id or (expected and expected.sandbox_id != new.sandbox_id):
            raise ValueError("exchange requires a lease for the same sandbox")
        current = self._records.get(new.sandbox_id)
        if current is None:
            if expected is not None:
                return False
        elif expected is None or not current.same_lease(expected):
            return False
        self._records[new.sandbox_id] = _stored(new)
        return True

    async def forget_if(self, expected: SandboxRecord) -> bool:
        current = self._records.get(expected.sandbox_id)
        if current is None or not current.same_lease(expected):
            return False
        del self._records[expected.sandbox_id]
        return True

    async def claim(
        self, sandbox_id: str, *, expected: str | None, provider_id: str, spec: SandboxSpec
    ) -> SandboxRecord | None:
        current = self._records.get(sandbox_id)
        if current and (current.owner_id or current.transition):
            return _stored(current)
        if (current.provider_id if current is not None else None) == expected:
            await self.exchange(
                current, SandboxRecord(sandbox_id, provider_id, spec, lease_id=uuid4().hex)
            )
        return await self.get(sandbox_id)

    async def forget(self, sandbox_id: str) -> None:
        current = self._records.get(sandbox_id)
        if current and current.owner_id is None and current.transition is None:
            await self.forget_if(current)
