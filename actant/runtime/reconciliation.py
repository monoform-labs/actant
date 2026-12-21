"""External verdicts for local and Temporal runs. Only the host verifies provider evidence."""

from dataclasses import replace

import actant.runtime.effects as effects
import actant.runtime.name_cleanup as name_cleanup
import actant.runtime.resources as resources
import actant.runtime.stops as stops
from actant.runtime.evidence import require_reference
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import RuntimeStores


async def tool_effect(
    stores: RuntimeStores, agent_id: str, thread_id: str, call_id: str
) -> effects.ToolEffect | None:
    """Return the durable invocation attempt registered for this scoped call."""
    try:
        await stores.threads.get(agent_id, thread_id)
    except KeyError:
        return None
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        return await effects.lookup(tx, call_id)


async def reconcile_tool_effect(
    stores: RuntimeStores,
    agent_id: str,
    thread_id: str,
    call_id: str,
    *,
    operation_id: str,
    applied: bool,
    evidence: str,
) -> effects.ToolEffect:
    """Attest the provider's final outcome. The host must first rule out further work.

    Keep sensitive data out of the evidence reference. This never retries a call, changes
    the recorded tool result or starts a run.
    """
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        final = await effects.record_verdict(
            tx, call_id, operation_id=operation_id, applied=applied, evidence=evidence
        )
        await stops.refresh_verdicts(tx, final.run_id)
        return final


async def reconcile_sandbox_absence(
    stores: RuntimeStores,
    agent_id: str,
    thread_id: str,
    run_id: str,
    *,
    lease_id: str,
    transition: str,
    provider_id: str,
    evidence: str,
) -> bool:
    """Attest a lost allocation or close has ended with no live provider resource.

    First quiesce its worker, verify provider absence and rule out any late open.
    This never calls the provider. Persist the verdict before clearing the exact lease.
    """
    require_reference(evidence)
    if (
        not isinstance(lease_id, str)
        or not isinstance(provider_id, str)
        or transition not in ("allocating", "unknown", "closing")
        or bool(provider_id) != (transition == "closing")
        or not lease_id
    ):
        raise ValueError("expected a held lease and a short external evidence reference")
    record = await stores.sandboxes.get(thread_id)
    async with stores.thread_transaction(agent_id, thread_id) as tx:
        owner = await resources.owner_for(tx, run_id)
        thread = await tx.threads.get(agent_id, thread_id)
        if (
            not owner
            or thread.active_run_id == run_id
            or not await tx.receipts.get("completion", run_id)
        ):
            raise ValueError("a managed allocation requires a closed run with recorded ownership")
        proof = Receipt(
            "sandbox_absent",
            lease_id,
            {
                "run_id": run_id,
                "provider_id": provider_id,
                "transition": transition,
                "evidence": evidence,
            },
            position=owner.generation,
        )
        previous = await tx.receipts.get(proof.kind, proof.key)
        if previous and previous != proof:
            raise ValueError("the recorded sandbox verdict is immutable")
        if record is None or (
            record.owner_id,
            record.lease_id,
            record.provider_id,
            record.transition,
        ) != (owner.id, lease_id, provider_id, transition):
            return previous is not None and (record is None or record.lease_id != lease_id)
        if previous is None:
            await tx.receipts.put(proof)
    # Separate stores can lose this acknowledgement. Repeating the same proof is safe.
    if await stores.sandboxes.forget_if(record):
        return True
    current = await stores.sandboxes.get(thread_id)
    return current is None or current.lease_id != lease_id


async def reconcile_name_cleanup(
    stores: RuntimeStores, work: name_cleanup.NameCleanup, *, evidence: str
) -> bool:
    """Attest completion after quiescing the hook and verifying its full external outcome.

    The operator must also finish any omitted work. This never invokes the callback.
    Retry with the same evidence after a lost acknowledgement.
    """
    row = await name_cleanup.attest(stores, work, evidence)
    if row.state == "done":
        return True
    if work.action == "workspace" and row.state == "invoking":
        held = name_cleanup.reservation(work.thread_id, work.token)
        if not await stores.sandboxes.forget_if(held):
            current = await stores.sandboxes.get(work.thread_id)
            if current and current.lease_id == held.lease_id:
                return False

    async with stores.thread_transaction(work.agent_id, work.thread_id) as tx:
        current = await tx.receipts.get(row.kind, row.key)
        done = replace(row, state="done")
        if current != row:
            return current == done
        if work.action == "children":
            await stops.acknowledge(tx, work.run_id, descendants=True)
        else:
            await resources.confirm_hook(tx, work.run_id)
        await tx.receipts.put(done)
        return True
