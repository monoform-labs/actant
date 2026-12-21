"""A multi-actor caller can stop all selected work without following another submission."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from actant.infra.json_values import fingerprint
from actant.runtime import (
    AgentRuntime,
    CancellationState,
    SubmissionState,
    admission,
    thread_drained,
)
from actant.runtime.types.threads import ThreadStatus
from test_stop_commit import active


async def stage(runtime, tx, key="close"):
    return await runtime.stage_thread_stop(tx, operation_id=key)


async def test_select_the_active_run_and_all_unclaimed_inputs_once(stores):
    runtime, handle = await active(stores)
    async with stores.thread_transaction("a", "t") as tx:
        first = await runtime.admit_message(tx, "one", key="one")
        second = await runtime.admit_message(tx, "two", key="two")
        chosen = await stage(runtime, tx)
        target, *withdrawn = chosen
        assert target.active and target.run_id == "run"
        assert target.state == CancellationState.REQUESTED
        assert {w.request_id for w in withdrawn} == {first.request_id, second.request_id}
        assert all(w.terminal for w in withdrawn)
    handle.cancel.assert_not_awaited()

    async with stores.thread_transaction("a", "t") as tx:
        for receipt in first, second:
            saved = await admission.lookup(tx, receipt.request_id)
            assert saved and saved.state == SubmissionState.CANCELLED
        late = await runtime.admit_message(tx, "late")
        assert await stage(runtime, tx) == chosen
        assert await admission.lookup(tx, late.request_id) == late
        assert (await tx.threads.get("a", "t")).status == ThreadStatus.ACTIVE
        with pytest.raises(ValueError, match="different runtime"):
            await stage(AgentRuntime(client=Mock(namespace="other"), stores=stores), tx)


async def test_empty_selection_cannot_pick_up_a_later_input(stores):
    runtime = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        assert await stage(runtime, tx) == ()
        late = await runtime.admit_message(tx, "late")
        assert await stage(runtime, tx) == ()
        assert await admission.lookup(tx, late.request_id) == late
        [withdrawn] = await stage(runtime, tx, "next")
        assert withdrawn.terminal and withdrawn.request_id == late.request_id
        assert (await tx.threads.get("a", "t")).status == ThreadStatus.CANCELLED


async def test_wrong_scope_rolls_back_the_owner_and_earlier_withdrawals(stores):
    runtime, handle = await active(stores)
    async with stores.thread_transaction("a", "t") as tx:
        first = await runtime.admit_message(tx, "one")
        second = await runtime.admit_message(tx, "two")
        row = await tx.receipts.get("inbox", second.request_id)
        assert row
        await tx.receipts.put(replace(row, scope="other"))
    with pytest.raises(ValueError, match="another runtime"):
        async with stores.thread_transaction("a", "t") as tx:
            await stage(runtime, tx)
    async with stores.thread_transaction("a", "t") as tx:
        assert await admission.lookup(tx, first.request_id) == first
        assert not await tx.receipts.get("closing", "run")
        assert not await tx.receipts.get("drain", "close")
        assert not await tx.receipts.ordered("stop")
    handle.cancel.assert_not_awaited()


async def test_corrupted_drain_cannot_substitute_a_different_request(stores):
    runtime = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        first = await runtime.admit_message(tx, "one")
        await runtime.admit_message(tx, "two")
        await stage(runtime, tx)
        row = await tx.receipts.get("drain", "close")
        assert row
        selection = dict(row.data["selection"])
        pending = dict(selection["pending"])
        pending["replaced"] = pending.pop(first.request_id)
        selection["pending"] = pending
        await tx.receipts.put(replace(row, data={**row.data, "selection": selection}))
        with pytest.raises(ValueError, match="damaged"):
            await stage(runtime, tx)
        await tx.receipts.put(
            replace(row, data={"selection": selection, "digest": fingerprint(selection)})
        )
        with pytest.raises(ValueError, match="withdrawal"):
            await stage(runtime, tx)


async def test_missing_or_foreign_selection_does_not_target_an_active_run(stores):
    runtime, handle = await active(stores)
    with pytest.raises(KeyError, match="unknown"):
        await runtime.dispatch_thread_stop("a", "t", operation_id="unknown")
    async with stores.thread_transaction("a", "t") as tx:
        await stage(runtime, tx)
    other = AgentRuntime(client=Mock(namespace="other"), stores=stores)
    with pytest.raises(ValueError, match="different runtime"):
        await other.dispatch_thread_stop("a", "t", operation_id="close")
    handle.cancel.assert_not_awaited()


async def test_an_in_flight_stop_is_joined_after_durable_selection(stores):
    import asyncio

    runtime, handle = await active(stores)
    entered, release = asyncio.Event(), asyncio.Event()

    async def barrier():
        entered.set()
        await release.wait()

    handle.cancel.side_effect = barrier
    async with stores.thread_transaction("a", "t") as tx:
        await runtime.admit_message(tx, "pending")
        selection = await stage(runtime, tx)

    async def send():
        return await runtime.dispatch_thread_stop("a", "t", operation_id="close")

    async with asyncio.timeout(8):
        attempt = asyncio.create_task(send())
        try:
            await entered.wait()
            assert await send() == selection
            async with stores.thread_transaction("a", "t") as tx:
                assert await stage(runtime, tx) == selection
        finally:
            release.set()
            current, withdrawn = await attempt
    assert current.acknowledged and current.operation_id == selection[0].operation_id
    assert withdrawn == selection[1]
    assert await send() == (current, withdrawn)
    handle.cancel.assert_awaited_once()


async def test_empty_selection_does_not_stop_a_successor(stores):
    runtime = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        assert await stage(runtime, tx) == ()
    successor, handle = await active(stores)
    assert await successor.dispatch_thread_stop("a", "t", operation_id="close") == ()
    handle.cancel.assert_not_awaited()


async def test_release_fails_after_a_new_admission_even_if_it_was_withdrawn(stores):
    runtime = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(KeyError):
            await thread_drained(tx, operation_id="absent")
        await runtime.admit_message(tx, "pending")
        assert not await thread_drained(tx)
        await stage(runtime, tx)
        assert await thread_drained(tx, operation_id="close")
        await runtime.admit_message(tx, "late")
        await stage(runtime, tx, key="new")
        assert await thread_drained(tx, operation_id="new")
        with pytest.raises(ValueError, match="advanced"):
            await thread_drained(tx, operation_id="close")


@pytest.mark.parametrize("phase", ["invoking", "preparing", "unresolved", "missing"])
async def test_an_older_unsettled_external_effect_prevents_release(stores, phase):
    from actant.runtime.interfaces.receipts import Receipt

    runtime = AgentRuntime(client=Mock(namespace="ns"), stores=stores)
    async with stores.thread_transaction("a", "t") as tx:
        await stage(runtime, tx)
        if phase == "missing":
            row = Receipt("effect_review", "prior", {"call": "operation"})
        else:
            row = Receipt("effect", "call", {"run_id": "prior"}, state=phase)
        await tx.receipts.put(row)
        assert not await thread_drained(tx, operation_id="close")


async def test_release_requires_actual_worker_cleanup_and_the_original_generation(stores):
    import asyncio

    from worker_fixtures import PausedModel, context, wait, worker
    from test_v2_cancel import terminal

    model = PausedModel()
    entered, release = asyncio.Event(), asyncio.Event()

    async def block(_):
        entered.set()
        await wait(release)

    async with worker(context(stores, model, cancel_children=block)) as (runtime, send):
        try:
            first = await send("first")
            await wait(model.entered[0])
            async with stores.thread_transaction("a", "t") as tx:
                await runtime.admit_message(tx, "queued")
                await stage(runtime, tx)
                assert not await thread_drained(tx, operation_id="close")
            target, queued = await runtime.dispatch_thread_stop("a", "t", operation_id="close")
            assert target.acknowledged and not target.terminal and queued.terminal
            await wait(entered)
            async with stores.thread_transaction("a", "t") as tx:
                assert (await tx.threads.get("a", "t")).active_run_id is None
                assert not await thread_drained(tx)
                assert not await thread_drained(tx, operation_id="close")
            release.set()
            assert await terminal(first) == "cancelled"
            async with stores.thread_transaction("a", "t") as tx:
                assert await thread_drained(tx, operation_id="close")
            second = await send("next")
            await wait(model.entered[1])
            retry, _ = await runtime.dispatch_thread_stop("a", "t", operation_id="close")
            assert retry.terminal and retry.operation_id == target.operation_id
            model.release_all()
            assert await terminal(second) == "stopped"
            async with stores.thread_transaction("a", "t") as tx:
                assert await thread_drained(tx)
                with pytest.raises(ValueError, match="advanced"):
                    await thread_drained(tx, operation_id="close")
        finally:
            release.set()
            model.release_all()
