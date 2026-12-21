"""Map an agent and thread to a Temporal workflow without separator ambiguity."""

import json
from hashlib import sha256

from actant.runtime.temporal.binding import bound_activity

from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.generations import current
from actant.runtime.temporal.types import TemporalRuntimeConfig


def delivery_scope(namespace: str, task_queue: str) -> str:
    return json.dumps([namespace, task_queue], separators=(",", ":"))


def receiving_route() -> tuple[str, str | None] | None:
    info = bound_activity()
    if info is None:
        return None
    return delivery_scope(info.namespace, info.task_queue), info.workflow_id


def legacy(prefix: str, agent_id: str, thread_id: str) -> str:
    return f"{prefix}-{agent_id}-{thread_id}"


def workflow(prefix: str, agent_id: str, thread_id: str) -> str:
    """Keep simple default IDs. Encoded IDs contain no legacy or child separator."""
    if (
        prefix == TemporalRuntimeConfig.workflow_id_prefix
        and "-" not in agent_id
        and "-" not in thread_id
    ):
        return legacy(prefix, agent_id, thread_id)
    encoded = json.dumps([prefix, agent_id, thread_id], separators=(",", ":")).encode()
    return "actant.v2." + sha256(encoded).hexdigest()


async def require_route(tx: LockedThread, workflow_id: str, legacy_id: str, scope: str) -> None:
    """A new workflow ID must never split a running thread during cutover."""
    thread = await tx.threads.get(tx.agent_id, tx.thread_id)
    if thread.active_run_id is None:
        return
    owner = await current(tx)
    if owner is not None and owner.scope and owner.scope != scope:
        raise ValueError("the active run belongs to another task queue or namespace")
    active = owner.workflow_id if owner and owner.workflow_id else legacy_id
    if active != workflow_id:
        raise ValueError("drain the active workflow before changing its address")
