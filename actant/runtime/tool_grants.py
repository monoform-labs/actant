"""The winning turn and admission are independent of the mutable call projection."""

from dataclasses import asdict, dataclass, replace

from pydantic import TypeAdapter

from actant.infra.json_values import fingerprint
from actant.agents import AgentDefinition
from actant.infra.sandbox.store import spec_to_json
from actant.llm.arguments import parse_arguments
from actant.runtime.interfaces.receipts import Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.temporal.types import TurnResult
from actant.tools.base import Tool, ToolSchema
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from actant.tools.function import FunctionTool
from actant.tools.task import TaskTool
from actant.tools.service import ServiceTool

_RESULT = TypeAdapter(TurnResult)


def _handler(handler: object) -> tuple[str, str] | None:
    if not callable(handler):
        return None
    return (
        getattr(handler, "__module__", type(handler).__module__),
        getattr(handler, "__qualname__", type(handler).__qualname__),
    )


def workspace_configuration(agent: AgentDefinition) -> dict[str, object]:
    """Even a plain tool can return deliverables to be read from a lazy sandbox."""
    configuration: dict[str, object] = {}
    if agent.sandbox is not None:
        configuration["workspace"] = spec_to_json(agent.sandbox)
    if agent.sandbox_access is not None:
        configuration["access"] = asdict(agent.sandbox_access)
    return configuration


def contract(tool: Tool, schema: ToolSchema | None = None, *, agent: AgentDefinition) -> str:
    """Observable contract only. Deployments changing handler logic must drain old calls."""
    policy: dict[str, object] = {
        "class": _handler(type(tool)),
        "name": tool.name,
        "schema": tool.schema if schema is None else schema,
        "sandbox": bool(getattr(tool, "needs_sandbox", False)),
        "retry": getattr(tool, "retry_safe", False) is True,
        "admission": _handler(getattr(tool, "can_execute", None)),
        "resolution": _handler(getattr(tool, "on_resolve", None)),
    }
    policy.update(workspace_configuration(agent))
    if isinstance(tool, FunctionTool):
        policy.update(
            function=_handler(tool.function),
            approval=tool.approval if isinstance(tool.approval, str) else _handler(tool.approval),
            gate=_handler(tool.admission),
            callback=_handler(tool.resolve),
        )
    if isinstance(tool, ServiceTool):
        runner = tool.runner
        identity = getattr(runner, "service_identity", None)
        policy.update(
            service=_handler(tool.service_class),
            runner=_handler(type(runner)),
            target=identity() if callable(identity) else None,
            max_image_bytes=tool.max_image_bytes,
        )
    if isinstance(tool, TaskTool):
        policy.update(background=tool.background, parent=tool.parent_thread_id)
    return fingerprint(policy)


@dataclass(frozen=True)
class Grant:
    contract: str | None = None
    arguments: str | None = None
    workspace: str | None = None


def _record_key(record: ToolCallRecord, grant: Grant) -> str:
    saved = asdict(record)
    arguments = grant.arguments
    if grant.workspace is not None:
        return fingerprint([saved, arguments, grant.workspace])
    return fingerprint(saved if arguments is None else [saved, arguments])


async def remember_admission(tx: LockedThread, call_id: str, grant: Grant) -> None:
    """Read the exact persisted prompt after the store normalizes JSON numbers."""
    saved = await tx.tool_calls.get(call_id)
    if (saved.agent_id, saved.thread_id, saved.id) != (tx.agent_id, tx.thread_id, call_id):
        raise ValueError("tool admission belongs to another request")
    if await tx.receipts.get("tool_admission", call_id):
        raise ValueError("tool admission was already decided")
    await tx.receipts.put(
        Receipt(
            "tool_admission",
            call_id,
            {
                "turn_id": saved.turn_id,
                "record": _record_key(saved, grant),
                **asdict(grant),
            },
            state=saved.status,
        )
    )


async def _admission(
    tx: LockedThread, record: ToolCallRecord, turn: Receipt | None
) -> Grant | None:
    admission = await tx.receipts.get("tool_admission", record.id)
    if record.status == ToolCallStatus.REQUESTED:
        if admission or any(
            x is not None for x in (record.prompt, record.wait_request, record.result)
        ):
            return None
        return Grant()
    if admission is None:
        # In-flight calls from before the admission receipt keep their old contract.
        return Grant() if turn is None or "require_admission" not in turn.data else None
    policy = admission.data.get("contract")
    arguments = admission.data.get("arguments")
    workspace = admission.data.get("workspace")
    if workspace is not None and not isinstance(workspace, str):
        return None
    if not isinstance(policy, str) or (arguments is not None and not isinstance(arguments, str)):
        return None
    grant = Grant(policy, arguments, workspace)
    if (
        admission.state != record.status
        or admission.data.get("turn_id") != record.turn_id
        or admission.data.get("record") != _record_key(record, grant)
    ):
        return None
    return grant


async def offered(tx: LockedThread, record: ToolCallRecord) -> Grant | None:
    """A resolver reload cannot retroactively grant a tool the model never saw."""
    return await offered_for_head(tx, record, await tx.receipts.get("turn_head", record.run_id))


async def offered_for_head(
    tx: LockedThread, record: ToolCallRecord, head: Receipt | None
) -> Grant | None:
    """The caller has read this head under the same thread lock."""
    row = await tx.receipts.get("turn", record.turn_id)
    grant = await _admission(tx, record, row)
    if not grant:
        return None
    if row is None:
        # Only standalone or pre-receipt calls have no current turn or charge.
        if head is not None or await tx.receipts.get("budget", record.run_id) is not None:
            return None
        return grant
    if head is None or (head.data.get("turn_id"), head.position) != (
        record.turn_id,
        record.turn_index,
    ):
        return None
    if (
        row.state != "answered"
        or row.data["run_id"] != record.run_id
        or row.position != record.turn_index
    ):
        return None
    if "permitted" in row.data:
        permitted = row.data["permitted"]
        if not isinstance(permitted, list) or record.id not in permitted:
            return None
    if "contracts" in row.data:
        contracts = row.data["contracts"]
        policy = contracts.get(record.id) if isinstance(contracts, dict) else None
        if not isinstance(policy, str) or (
            grant.contract is not None and grant.contract != policy
        ):
            return None
        grant = replace(grant, contract=policy)
    result = _RESULT.validate_python(row.data["result"])
    # Older receipts refer to the stored assistant without its argument keys.
    keys = (
        row.data["argument_keys"]
        if "argument_keys" in row.data
        else await argument_keys(tx, result)
    )
    if not isinstance(keys, dict) or keys.get(record.id) != fingerprint(record.args):
        return None
    if not any(
        (call.id, call.name, call.group_id, call.run_id, call.turn_id, call.turn_index)
        == (
            record.id,
            record.name,
            record.group_id,
            record.run_id,
            record.turn_id,
            record.turn_index,
        )
        for call in result.tool_calls
    ):
        return None
    return grant


async def argument_keys(tx: LockedThread, result: TurnResult) -> dict[str, str]:
    """Bind the exact stored request, including JSONB's representation of numbers."""
    rows = await tx.messages.list_for_turn(tx.agent_id, tx.thread_id, result.turn_id)
    replies = [m for m in rows if m.role == "assistant"]
    if len(replies) != 1:
        raise ValueError("expected one assistant for a tool call group")
    calls = replies[0].tool_calls or []
    source = [(c.id, c.function.name, c.type) for c in calls]
    if source != [(c.id, c.name, "function") for c in result.tool_calls] or len(
        set(c.id for c in calls)
    ) != len(calls):
        raise ValueError("stored assistant does not match the tool call group")
    return {call.id: fingerprint(parse_arguments(call.function.arguments)) for call in calls}
