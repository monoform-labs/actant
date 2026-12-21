"""Only the durable opening or the existing thread may select a sandbox."""

import asyncio
from unittest.mock import Mock

import pytest
from worker_fixtures import context, worker

from actant.infra.sandbox import SandboxAccess
from actant.runtime import AgentRuntime, admission
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import StartRunInput


async def test_out_of_order_acknowledgement_carries_the_first_sandbox(stores):
    access = SandboxAccess("worker", writable=["mine"])
    async with worker(context(stores)) as (runtime, _):
        async with stores.thread_transaction("a", "t") as tx:
            original = await runtime.admit_message(
                tx, "original", sandbox_id="box", sandbox_access=access
            )
            later = await runtime.admit_message(tx, "later")
        # A signal with start uses the later sender's settings.
        await runtime.dispatch_message(later)
        handle = runtime.client.get_workflow_handle(later.workflow_id)
        assert await asyncio.wait_for(handle.result(), 10) == "stopped"
        result = await runtime.dispatch_message(original)
        assert result.terminal
    row = await stores.threads.get("a", "t")
    assert (row.sandbox_id, row.sandbox_access) == ("box", access)
    assert [
        m.content for m in await stores.messages.list_for_thread("a", "t") if m.role == "user"
    ] == ["original", "later"]


@pytest.mark.parametrize("established", [True, False])
@pytest.mark.parametrize("initial", ["owned", "shared"])
async def test_explicit_sandbox_or_access_conflicts_before_commit(stores, established, initial):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    box = "external" if initial == "shared" else None
    access = SandboxAccess("worker", writable=["one"]) if box else None
    async with stores.thread_transaction("a", "t") as tx:
        await runtime.admit_message(tx, "first", sandbox_id=box, sandbox_access=access, key="one")
        saved = await admission.accepted_message(tx, "one")
        assert saved
    if established:
        await RunActivities(context(stores)).start_run(
            StartRunInput(
                "a", "t", "run", 2, sandbox_id=box, sandbox_access=access, opening=[saved[1]]
            )
        )
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(ValueError, match="sandbox"):
            await runtime.admit_message(tx, "other", sandbox_id="different")
        with pytest.raises(ValueError, match="sandbox"):
            await runtime.admit_message(
                tx, "other", sandbox_access=SandboxAccess("worker", writable=["two"])
            )
        second = await runtime.admit_message(tx, "next")
        assert second.position == 2


async def test_cancelled_opening_and_stale_wake_cannot_choose_access(stores):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        stale = await runtime.admit_message(tx, "stale", sandbox_id="old", key="first")
        await admission.cancel_pending(tx, stale.request_id)
        await runtime.admit_message(tx, "replacement", key="next")
        previous = await admission.accepted_message(tx, "first")
        following = await admission.accepted_message(tx, "next")
        assert previous and following
    result = await RunActivities(context(stores)).start_run(
        StartRunInput(
            "a",
            "t",
            "run",
            2,
            sandbox_id="old",
            sandbox_access=SandboxAccess("other"),
            opening=[previous[1], following[1]],
        )
    )
    assert result.opening == [following[1]]
    row = await stores.threads.get("a", "t")
    assert (row.sandbox_id, row.sandbox_access) == (None, None)


@pytest.mark.parametrize("during", [True, False])
async def test_intervening_legacy_owner_cannot_consume_incompatible_work(stores, during):
    from actant.runtime.temporal.activities.threads import ThreadActivities
    from actant.runtime.temporal.types import ClaimInboxInput, FinalizeRunInput

    runtime = AgentRuntime(client=Mock(), stores=stores)
    ctx = context(stores)
    runs = RunActivities(ctx)
    async with stores.thread_transaction("a", "t") as tx:
        item = await runtime.admit_message(tx, "private", key="pending", sandbox_id="mine")
        saved = await admission.accepted_message(tx, "pending")
        assert saved
    await runs.start_run(StartRunInput("a", "t", "legacy", 1, sandbox_id="theirs"))
    if during:
        batch = await ThreadActivities(ctx).claim_inbox(
            ClaimInboxInput("a", "t", "legacy", "id", [saved[1]])
        )
        assert not batch
    else:
        await runs.finalize_run(FinalizeRunInput("a", "t", "legacy", "completed", 0))
        new = await runs.start_run(StartRunInput("a", "t", "new", 1, opening=[saved[1]]))
        assert new.skipped
    result = await runtime.message_receipt("a", "t", request_id=item.request_id)
    assert result and result.state == "failed" and "sandbox" in (result.reason or "")
    assert result.run_id is None
    assert not await stores.messages.list_for_thread("a", "t")
