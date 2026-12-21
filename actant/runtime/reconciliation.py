"""External verdicts for local and Temporal runs. Only the host verifies provider evidence."""

import actant.runtime.effects as effects
import actant.runtime.stops as stops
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
