"""``RunStore.finish`` must no-op on a missing run.

Temporal can redeliver ``finalize_run`` after the run row has been cleaned up.
Raising there would retry a doomed finalize forever.
"""

from __future__ import annotations

import pytest

from actant.runtime.stores import RuntimeStores
from actant.runtime.types.threads import RunStatus


@pytest.mark.asyncio
async def test_finish_on_missing_run_is_a_noop(stores: RuntimeStores) -> None:
    store = stores.runs
    # No create() — the run does not exist in the store.
    await store.finish("never-created", RunStatus.CANCELLED)
    # No exception means contract held; verify the row is still absent.
    with pytest.raises(KeyError):
        await store.get("never-created")


@pytest.mark.asyncio
async def test_finish_writes_status_when_run_exists(stores: RuntimeStores) -> None:
    store = stores.runs
    await store.create("a", "t", run_id="r1", max_turns=5)
    await store.finish("r1", RunStatus.EXHAUSTED)
    run = await store.get("r1")
    assert run.status == RunStatus.EXHAUSTED


@pytest.mark.asyncio
async def test_finish_is_idempotent_on_repeat_calls(stores: RuntimeStores) -> None:
    """A retried ``finalize_run`` activity may call ``finish`` twice
    for the same row. Both calls must succeed."""
    store = stores.runs
    await store.create("a", "t", run_id="r1", max_turns=5)
    await store.finish("r1", RunStatus.CANCELLED)
    await store.finish("r1", RunStatus.CANCELLED)
    run = await store.get("r1")
    assert run.status == RunStatus.CANCELLED
