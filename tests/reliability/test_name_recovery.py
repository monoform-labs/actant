"""Only explicit external verification can retire a lost name-only callback."""

import asyncio
from dataclasses import replace

import pytest
from test_name_cleanup import lost_reply

from actant.runtime import pending_name_cleanups, reconcile_name_cleanup
from actant.runtime.temporal.types import StartRunInput


@pytest.mark.parametrize("kind", ["workspace", "children"])
async def test_a_lost_cleanup_reply_requires_a_specific_immutable_confirmation(stores, kind):
    host = await lost_reply(stores, kind)
    [pending] = await pending_name_cleanups(stores, "a", "t")
    assert (pending.agent_id, pending.thread_id, pending.run_id, pending.action) == (
        "a",
        "t",
        "run",
        kind,
    )

    async def confirm(subject=pending, evidence="provider/1"):
        return await reconcile_name_cleanup(stores, subject, evidence=evidence)

    for changed in (
        replace(pending, agent_id="b"),
        replace(pending, thread_id="u"),
        replace(pending, run_id="next"),
        replace(pending, token="stale"),
        replace(pending, action="children" if kind == "workspace" else "workspace"),
    ):
        with pytest.raises((KeyError, ValueError)):
            await confirm(changed)
    with pytest.raises(ValueError):
        await confirm(evidence="invalid\0")
    assert await pending_name_cleanups(stores, "a", "t") == (pending,)
    if kind == "workspace":
        assert (await stores.sandboxes.get("t")).lease_id == pending.token
    assert all(await asyncio.gather(confirm(), confirm()))
    assert not await pending_name_cleanups(stores, "a", "t")
    assert not await stores.sandboxes.get("t")
    if kind == "workspace":
        async with stores.thread_transaction("a", "t") as tx:
            row = await tx.receipts.get("retirement", "run")
            assert row and row.state == "released"
    assert not (await host.runs.start_run(StartRunInput("a", "t", "next", 3))).conflict
    assert await confirm()
    with pytest.raises(ValueError):
        await confirm(evidence="other/2")


@pytest.mark.parametrize("after", [True, False])
async def test_reservation_cleanup_is_restartable_and_cannot_delete_another_lease(
    stores, monkeypatch, after
):
    from actant.infra.sandbox.base import SandboxSpec
    from actant.infra.sandbox.store import SandboxRecord

    host = await lost_reply(stores, "workspace")
    [pending] = await pending_name_cleanups(stores, "a", "t")
    forget = stores.sandboxes.forget_if

    async def interrupt(record):
        if after:
            assert await forget(record)
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(stores.sandboxes, "forget_if", interrupt)
        with pytest.raises(TimeoutError):
            await reconcile_name_cleanup(stores, pending, evidence="case/1")
    assert (await host.runs.start_run(StartRunInput("a", "t", "next", 3))).conflict
    with pytest.raises(ValueError):
        await reconcile_name_cleanup(stores, pending, evidence="case/other")
    winner = SandboxRecord("t", "shared", SandboxSpec(), lease_id="other")
    if after:
        assert await stores.sandboxes.exchange(None, winner)
    assert await reconcile_name_cleanup(stores, pending, evidence="case/1")
    assert await stores.sandboxes.get("t") == (winner if after else None)


@pytest.mark.parametrize("kind", ["workspace", "children"])
async def test_a_refused_ambiguous_name_can_be_finished_by_an_operator(stores, kind):
    from test_name_cleanup import ambiguous

    await ambiguous(stores, kind)
    [pending] = await pending_name_cleanups(stores, "a", "t")
    assert pending.action == kind
    assert await reconcile_name_cleanup(stores, pending, evidence="manual/1")
    assert not await pending_name_cleanups(stores, "a", "t")
