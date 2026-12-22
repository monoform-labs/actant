"""Activities that admit, execute, resolve, and finalize tool calls."""

from __future__ import annotations

import inspect
import mimetypes
from collections.abc import Mapping
from typing import Any, cast

from temporalio import activity

from actant.core import JSONObject
from actant.agents import AgentDefinition
from actant.infra.temporal import heartbeating
from actant.runtime.events.runtime import RuntimeEvents
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    ActivityName,
    AdmitDecision,
    AdmitInput,
    AdmitOutcome,
    ExecuteInput,
    ExecuteOutcome,
    ExecuteStatus,
    ResolveToolInput,
)
from actant.runtime.types.context import TurnContext
from actant.tools.admission import (
    ToolCallView,
    ToolCanExecute,
    ToolDecision,
    ToolDecisionKind,
    ToolResolution,
    ToolResolve,
)
from actant.tools.base import CallContext, MetadataKey, Tool, ToolInvocation, ToolResult, calling
from actant.tools.calls import TERMINAL, ToolCallRecord, ToolCallStatus

#: The result of a call whose worker was lost while it ran, when its tool is not
#: ``retry_safe``: the model decides what to do, knowing the effect is uncertain.
TOOL_INTERRUPTED = (
    "interrupted: the worker running this call stopped before it returned, so it may or "
    "may not have taken effect. Check for its effect before calling it again."
)

#: What is stored as the answer of a call no one answered in time.
_TIMED_OUT: JSONObject = {"timed_out": True}


class ToolActivities:
    """Activities for one parallel tool group."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    @activity.defn(name=ActivityName.ADMIT_TOOL)
    async def admit_tool(self, payload: AdmitInput) -> AdmitOutcome:
        """Classify one tool as allowed, blocked, or waiting."""
        record = await self.context.stores.tool_calls.get(payload.tool_call_id)
        if record.status in TERMINAL:
            return AdmitOutcome(tool_call_id=record.id, decision=AdmitDecision.DENY)
        async with heartbeating():
            try:
                decision, prompt = await self._decide(record)
            except Exception as exc:  # noqa: BLE001 -- the tool's own code
                decision, prompt = ToolDecision.deny(f"admission_error: {exc}"), ""

        if decision.kind == ToolDecisionKind.DENY:
            return await self._deny(record, decision.reason or "Tool call denied")
        if decision.kind == ToolDecisionKind.AWAIT_HUMAN:
            return await self._wait(record, decision, prompt)
        if not await self.context.stores.tool_calls.update_status(
            record.id, ToolCallStatus.RUNNING
        ):
            return AdmitOutcome(tool_call_id=record.id, decision=AdmitDecision.DENY)
        return AdmitOutcome(tool_call_id=record.id, decision=AdmitDecision.EXECUTE)

    async def _decide(self, record: ToolCallRecord) -> tuple[ToolDecision, str]:
        """What the tool says of this call, and how to describe it to a person."""
        agent = await self.context.agent(record.agent_id, record.thread_id)
        tool = agent.tool(record.name)
        if tool is None:
            return ToolDecision.deny(f"Tool {record.name} not found"), ""
        # Built as execution builds it, so ``can_execute`` sees the invocation that will run.
        invocation = await tool.build(record.args, await self._call_context(agent, tool, record))
        context = TurnContext(
            agent=agent,
            system_prompt=agent.persona,
            messages=await self.context.stores.messages.list_for_thread(
                record.agent_id, record.thread_id
            ),
            thread_id=record.thread_id,
            turn_id=record.turn_id,
            turn_index=record.turn_index,
        )
        decision = await _tool_decision(tool, record, invocation, context)
        return decision, decision.reason or invocation.get_description()

    async def _deny(self, record: ToolCallRecord, reason: str) -> AdmitOutcome:
        result = ToolResult.fail(reason)
        result.tool_call_id = record.id
        if await self.context.stores.tool_calls.update_status(
            record.id, ToolCallStatus.BLOCKED, result=result.to_dict()
        ):
            events = await self._events(record)
            await events.on_tool_result(record.id, result, record.turn_id)
        return AdmitOutcome(tool_call_id=record.id, decision=AdmitDecision.DENY, reason=reason)

    async def _wait(
        self, record: ToolCallRecord, decision: ToolDecision, prompt: str
    ) -> AdmitOutcome:
        request = decision.wait_request.to_dict() if decision.wait_request is not None else None
        if not await self.context.stores.tool_calls.update_status(
            record.id, ToolCallStatus.WAITING, prompt=prompt, wait_request=request
        ):
            return AdmitOutcome(tool_call_id=record.id, decision=AdmitDecision.DENY)
        events = await self._events(record)
        await events.on_tool_waiting(record.id, prompt, record.turn_id, wait_request=request)
        return AdmitOutcome(
            tool_call_id=record.id,
            decision=AdmitDecision.AWAIT_HUMAN,
            reason=decision.reason,
            wait_request=request,
        )

    @activity.defn(name=ActivityName.EXECUTE_TOOL)
    async def execute_tool(self, payload: ExecuteInput) -> ExecuteOutcome:
        """Execute and persist one previously admitted tool call.

        Whatever the tool raises is its result. A result that could not be stored raises:
        the next attempt knows the call may have run, and says so.
        """
        record = await self.context.stores.tool_calls.get(payload.tool_call_id)
        if record.status in TERMINAL:
            return _outcome_from_record(record)
        # Heartbeats keep Temporal from mistaking a slow sandbox or tool for a dead
        # worker, and let a cancellation reach it.
        async with heartbeating():
            try:
                result = await self._run_tool(record, payload.context)
            except Exception as exc:  # noqa: BLE001 -- the tool's own code
                result = ToolResult.fail(f"Tool execution error: {exc}")
        return await self._save_result(record, result)

    async def _run_tool(
        self, record: ToolCallRecord, context: Mapping[str, Any] | None
    ) -> ToolResult:
        agent = await self.context.agent(record.agent_id, record.thread_id)
        tool = agent.tool(record.name)
        if tool is None:
            return ToolResult.fail(f"Tool {record.name} not found")
        if _lost_before(tool):
            return ToolResult.fail(TOOL_INTERRUPTED)
        ctx = await self._call_context(agent, tool, record, context)
        with calling(ctx):
            invocation = await tool.build(record.args, ctx)
            result = await invocation.execute()
        return await self._materialise(agent, record, ctx, result)

    async def _save_result(self, record: ToolCallRecord, result: ToolResult) -> ExecuteOutcome:
        """Store a call's result and announce it; the first result a call is given stands."""
        result.tool_call_id = record.id
        status = ToolCallStatus.COMPLETED if result.error is None else ToolCallStatus.FAILED
        if not await self.context.stores.tool_calls.update_status(
            record.id, status, result=result.to_dict()
        ):
            return _outcome_from_record(await self.context.stores.tool_calls.get(record.id))
        events = await self._events(record)
        waited = record.status is ToolCallStatus.WAITING
        announce = events.on_tool_resolved if waited else events.on_tool_result
        await announce(record.id, result, record.turn_id)
        return _outcome(record.id, result)

    async def _events(self, record: ToolCallRecord) -> RuntimeEvents:
        thread = await self.context.stores.threads.get(record.agent_id, record.thread_id)
        return self.context.events(
            thread, run_id=record.run_id, turn_id=record.turn_id, turn_index=record.turn_index
        )

    async def _call_context(
        self,
        agent: AgentDefinition,
        tool: object,
        record: ToolCallRecord,
        context: Mapping[str, Any] | None = None,
    ) -> CallContext:
        """What the tool is being built for. The sandbox is opened only for tools
        that declared they need it, so a plain tool never waits on one."""
        thread = await self.context.stores.threads.get(record.agent_id, record.thread_id)
        sandbox = None
        if getattr(tool, "needs_sandbox", False):
            sandbox = await self.context.sandbox_for(agent, thread)
        return CallContext(
            agent_id=record.agent_id,
            thread_id=record.thread_id,
            run_id=record.run_id,
            tool_call_id=record.id,
            turn_id=record.turn_id,
            sandbox=sandbox,
            sandbox_access=None
            if sandbox is None
            else thread.sandbox_access or agent.sandbox_access,
            parent_thread_id=thread.parent_thread_id,
            context=context or {},
            asset_store=self.context.asset_store,
        )

    async def _materialise(
        self,
        agent: AgentDefinition,
        record: ToolCallRecord,
        ctx: CallContext,
        result: ToolResult,
    ) -> ToolResult:
        """Store the deliverables a terminal result names, and attach their refs.

        Any terminal result may list ``deliverables`` (workspace paths); the
        ``finish`` tool is the explicit way to do it. A missing file or sink is
        the tool's failure, and not terminal, so the model can correct it.
        """
        raw = result.metadata.get(MetadataKey.DELIVERABLES)
        if not result.metadata.get(MetadataKey.TERMINAL) or not raw:
            return result
        paths = [str(item) for item in raw] if isinstance(raw, list) else []
        if not paths:
            return result
        if self.context.artifact_sink is None:
            return _not_terminal(
                result, "deliverables were listed but the worker has no artifact sink"
            )
        sandbox = ctx.sandbox
        if sandbox is None:
            thread = await self.context.stores.threads.get(record.agent_id, record.thread_id)
            sandbox = await self.context.sandbox_for(agent, thread)
        names = [path.rsplit("/", 1)[-1] for path in paths]
        if len(set(names)) < len(names):  # stored by name: one would replace the other
            return _not_terminal(result, "deliverables need distinct file names")
        refs: list[dict[str, object]] = []
        for path in paths:
            try:
                data = await sandbox.read(path)
            except Exception as exc:  # noqa: BLE001 -- the path is the model's claim
                return _not_terminal(result, f"deliverable {path!r} could not be read: {exc}")
            mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
            name = path.rsplit("/", 1)[-1]
            ref = await self.context.artifact_sink.save(record.thread_id, name, data, mime)
            refs.append(ref.to_dict())
        result.metadata[MetadataKey.ARTIFACTS] = refs
        return result

    @activity.defn(name=ActivityName.RESOLVE_TOOL)
    async def resolve_tool(self, payload: ResolveToolInput) -> ExecuteOutcome:
        """Persist a resolution delivered after the workflow's durable wait."""
        record = await self.context.stores.tool_calls.get(payload.tool_call_id)
        if record.status in TERMINAL:
            return _outcome_from_record(record)
        if record.status is not ToolCallStatus.WAITING:
            reason = f"Tool call is {record.status}, not waiting"
            return await self._save_result(record, ToolResult.fail(reason))

        if record.resolution is None:  # an answer that came just now still stands
            await self.context.stores.tool_calls.answer(record.id, _TIMED_OUT)
            record = await self.context.stores.tool_calls.get(record.id)
        if record.resolution is None or record.resolution == _TIMED_OUT:
            return await self._save_result(
                record, ToolResult.fail("Deferred tool resolution timed out")
            )
        async with heartbeating():
            result = await self._apply_resolution(
                record, ToolResolution.from_dict(record.resolution)
            )
        return await self._save_result(record, result)

    async def _apply_resolution(
        self, record: ToolCallRecord, resolution: ToolResolution
    ) -> ToolResult:
        try:
            agent = await self.context.agent(record.agent_id, record.thread_id)
            tool = agent.tool(record.name)
            if tool is None or not callable(getattr(tool, "on_resolve", None)):
                return ToolResult.ok(resolution.output())
            if _lost_before(tool):
                return ToolResult.fail(TOOL_INTERRUPTED)
            resolve = cast(ToolResolve, tool).on_resolve
            if "ctx" in inspect.signature(resolve).parameters:
                ctx = await self._call_context(agent, tool, record)
                return await cast(Any, resolve)(record, resolution, ctx=ctx)
            return await resolve(record, resolution)
        except Exception as error:  # noqa: BLE001 -- the tool's own code
            return ToolResult.fail(f"on_resolve failed: {error}")

    @activity.defn(name=ActivityName.FINALIZE_TOOL_GROUP)
    async def finalize_tool_group(self, group_id: str) -> None:
        """Append one canonical tool-result message for every group member."""
        records = await self.context.stores.tool_calls.get_group(group_id)
        for record in sorted(records, key=lambda item: item.id):
            result = record.result if isinstance(record.result, dict) else {"error": "No result"}
            await self.context.stores.messages.append_tool_result(
                record.agent_id,
                record.thread_id,
                record.turn_id,
                record.id,
                record.name,
                result,
            )


def _lost_before(tool: object) -> bool:
    """An earlier attempt may have run this tool, and it is not one to run twice."""
    attempted = activity.in_activity() and activity.info().attempt > 1
    return attempted and not getattr(tool, "retry_safe", False)


async def _tool_decision(
    tool: Tool,
    call: object,
    invocation: ToolInvocation,
    context: TurnContext,
) -> ToolDecision:
    if callable(getattr(tool, "can_execute", None)):
        return await cast(ToolCanExecute, tool).can_execute(
            cast(ToolCallView, call), invocation, context
        )
    return ToolDecision.execute()


def _not_terminal(result: ToolResult, reason: str) -> ToolResult:
    """The failure that takes a terminal result's place, so the run goes on."""
    failed = ToolResult.fail(reason)
    failed.metadata = {k: v for k, v in result.metadata.items() if k != MetadataKey.TERMINAL}
    return failed


def _result_from_record(record: ToolCallRecord) -> ToolResult:
    raw = record.result if isinstance(record.result, dict) else {}
    error = raw.get("error")
    raw_metadata = raw.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    if isinstance(error, str):
        return ToolResult(tool_call_id=record.id, error=error, metadata=metadata)
    return ToolResult(tool_call_id=record.id, output=raw.get("result"), metadata=metadata)


def _outcome(tool_call_id: str, result: ToolResult) -> ExecuteOutcome:
    return ExecuteOutcome(
        tool_call_id=tool_call_id,
        status=ExecuteStatus.COMPLETED if result.is_success() else ExecuteStatus.FAILED,
        terminal=bool(result.metadata.get(MetadataKey.TERMINAL)),
    )


def _outcome_from_record(record: ToolCallRecord) -> ExecuteOutcome:
    return _outcome(record.id, _result_from_record(record))
