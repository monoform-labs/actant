"""Sandbox records: the spec round trip and the store's compare-and-set."""

from __future__ import annotations

import pytest

from actant.runtime.stores import RuntimeStores
from actant.infra.sandbox import SandboxSpec, Storage
from actant.infra.sandbox.base import Location, Mount, Restore
from actant.infra.sandbox.protocol import ServiceConfig
from actant.infra.sandbox.store import spec_from_json, spec_to_json


def test_a_spec_round_trips_through_json_without_its_image() -> None:
    spec = SandboxSpec(
        backend="modal",
        image=object(),
        env={"A": "1"},
        region=("us-east", "us-west"),
        secrets=("bucket",),
        storage=Storage.DISK_SYNC,
        services={
            "room": "pkg.mod:Room",
            "author": ServiceConfig(path="pkg.mod:Author", processes=2, env={"N": "4"}),
        },
        push_exclude=("renders",),
        gpu="L4",
        restore=(
            Restore(Location("b", "work/s1/"), "room", push=True),
            Restore(Location("b", "captures/c1/"), "room/capture", push=False),
        ),
        mounts=(Mount(Location("b", "frames/"), "frames"),),
    )
    data = spec_to_json(spec)
    assert "image" not in data and data["storage"] == "disk_sync"
    back = spec_from_json(data)
    assert back.image is None
    assert back == SandboxSpec(**{**spec.__dict__, "image": None})
    # A field a newer actant wrote is dropped, not refused.
    assert spec_from_json({**data, "later": 1}) == back


@pytest.mark.asyncio
async def test_the_store_sets_an_id_only_over_the_one_expected(
    stores: RuntimeStores,
) -> None:
    store, spec = stores.sandboxes, SandboxSpec(backend="local", image=object())
    assert await store.claim("s", expected=None, provider_id="a", spec=spec) is None
    assert (await store.reserve("s", spec)).provider_id is None
    first = await store.claim("s", expected=None, provider_id="a", spec=spec)
    assert first is not None and first.provider_id == "a" and first.spec.image is None
    assert await store.reserve("s", spec) == first
    lost = await store.claim("s", expected=None, provider_id="b", spec=spec)
    assert lost == first
    moved = await store.claim("s", expected="a", provider_id="c", spec=spec)
    assert moved is not None and moved.provider_id == "c"
    assert not await store.forget("s", provider_id="another")
    assert await store.get("s") is not None
    record = await store.get("s")
    assert record is not None
    await store.forget("s", provider_id=record.provider_id)
    assert await store.get("s") is None
    assert await store.claim("s", expected="c", provider_id="d", spec=spec) is None
