"""Activities that admit, execute, resolve, and finalize tool calls."""

from __future__ import annotations

import asyncio
import inspect
import json
import mimetypes
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from collections.abc import Mapping
from typing import Any, cast

from temporalio import activity

from actant.agents import AgentDefinition
from actant.infra.temporal import heartbeating
import actant.runtime.effects as effects
import actant.runtime.temporal.activities.tool_groups as tool_groups
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.tool_grants import Grant, contract, offered, remember_admission
from actant.runtime.temporal.binding import attempt, bound_activity, retried_host
from actant.runtime.temporal.ownership import worker_owns_run
from actant.runtime.temporal.types import (
    ActivityName,
    AdmitDecision,
    AdmitInput,
    AdmitOutcome,
    ExecuteInput,
    ExecuteOutcome,
    ExecuteStatus,
    ResolveToolInput,
    ToolGroupInput,
)
from actant.runtime.types.context import TurnContext
from actant.runtime.types.threads import AgentThread
from actant.tools.admission import (
    ToolCallView,
    ToolCanExecute,
    ToolDecision,
    ToolDecisionKind,
    ToolResolution,
    ToolResolve,
)
from actant.tools.base import CallContext, MetadataKey, Tool, ToolInvocation, ToolResult, calling
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from actant.tools.finish import deliverable_paths


#: The result of a call whose worker was lost while it ran, when its tool is not
#: ``retry_safe``: the model decides what to do, knowing the effect is uncertain.
TOOL_INTERRUPTED = (
    "interrupted: the worker running this call stopped before it returned, so it may or "
    "may not have taken effect. Check for its effect before calling it again."
)


class ToolActivities:
    """Activities for one parallel tool group."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    async def _load(
        self, payload: AdmitInput | ExecuteInput | ResolveToolInput
    ) -> ToolCallRecord | None:
        """Check ownership before returning even a saved decision to a worker."""
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            if not await worker_owns_run(tx, payload.run_id):
                return None
            try:
                record = await tx.tool_calls.get(payload.tool_call_id)
            except KeyError:
                return None
            return record if _owns_call(payload, record) else None

    @activity.defn(name=ActivityName.ADMIT_TOOL)
    async def admit_tool(self, payload: AdmitInput) -> AdmitOutcome:
        """Check for a concurrent stop even after publishing a prompt."""
        async with heartbeating():
            outcome = await self._admit(payload)
            async with self.context.stores.thread_transaction(
                payload.agent_id, payload.thread_id
            ) as tx:
                if await tx.receipts.get("closing", payload.run_id) and await worker_owns_run(
                    tx, payload.run_id
                ):
                    return AdmitOutcome(payload.tool_call_id, AdmitDecision.DENY, cancelled=True)
            return outcome

    async def _admit(self, payload: AdmitInput) -> AdmitOutcome:
        """Classify one tool as allowed, blocked, or waiting."""
        stores = self.context.stores
        record = await self._load(payload)
        if record is None:
            return AdmitOutcome(payload.tool_call_id, AdmitDecision.DENY)
        if record.status != ToolCallStatus.REQUESTED:
            if record.status not in tool_groups.TERMINAL and not await self._offered(record):
                return AdmitOutcome(record.id, AdmitDecision.DENY)
            return _admission_from_record(record)
        permitted = await self._offered(record)
        policy = ""
        try:
            agent, tool, policy = await self._resolve(record, permitted)
            outcome = await self._classify(payload, record, agent, tool)
            self._check_policy(agent, tool, policy)
        except Exception as exc:  # noqa: BLE001 -- application code
            outcome = AdmitOutcome(record.id, AdmitDecision.DENY, f"admission_error: {exc}")

        result = None
        prompt = None
        if outcome.decision == AdmitDecision.DENY:
            status = ToolCallStatus.BLOCKED
            result = ToolResult.fail(outcome.reason or "Tool call denied")
            result.tool_call_id = record.id
        elif outcome.decision == AdmitDecision.AWAIT_HUMAN:
            status = ToolCallStatus.WAITING
            prompt = outcome.reason or ""
        else:
            status = ToolCallStatus.RUNNING

        async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
            if not await effects.writable(tx, record, ToolCallStatus.REQUESTED):
                current = await tx.tool_calls.get(record.id)
                if not _owns_call(payload, current):
                    return AdmitOutcome(record.id, AdmitDecision.DENY)
                return _admission_from_record(current)
            if not await tx.tool_calls.update_status(
                record.id,
                status,
                result=result.to_dict() if result else None,
                prompt=prompt,
                wait_request=outcome.wait_request,
            ):
                return _admission_from_record(await tx.tool_calls.get(record.id))
            if status in (ToolCallStatus.RUNNING, ToolCallStatus.WAITING):
                await remember_admission(tx, record.id, policy)
            thread = await tx.threads.get(record.agent_id, record.thread_id)

        events = self.context.events(
            thread, run_id=record.run_id, turn_id=record.turn_id, turn_index=record.turn_index
        )
        if result:
            await events.on_tool_result(record.id, result, record.turn_id)
        if prompt is not None:
            await events.on_tool_waiting(
                record.id, prompt, record.turn_id, wait_request=outcome.wait_request
            )
        return outcome

    async def _offered(self, record: ToolCallRecord) -> Grant | None:
        async with self.context.stores.thread_transaction(record.agent_id, record.thread_id) as tx:
            if not await effects.writable(tx, record, record.status):
                return None
            return await offered(tx, record)

    @staticmethod
    def _check_policy(agent: AgentDefinition, tool: Tool, expected: str | None) -> str:
        observed = contract(tool)
        if (expected is not None and expected != observed) or agent.allowed_tool(
            tool.name
        ) is not tool:
            raise ValueError("tool definition changed during the request")
        return observed

    async def _resolve(
        self, record: ToolCallRecord, permitted: Grant | None
    ) -> tuple[AgentDefinition, Tool, str]:
        if not permitted:
            raise ValueError("Tool was not offered for this request")
        agent = await self.context.agent(record.agent_id, record.thread_id)
        tool = agent.allowed_tool(record.name)
        if tool is None:
            raise ValueError(f"Tool {record.name} not found")
        if retried_host() and getattr(tool, "retry_safe", False) is not True:
            raise ValueError("a retried hosting activity requires a retry_safe tool")
        return agent, tool, self._check_policy(agent, tool, permitted.contract)

    async def _classify(
        self, payload: AdmitInput, record: ToolCallRecord, agent: AgentDefinition, tool: Tool
    ) -> AdmitOutcome:
        try:
            ctx = await self._call_context(agent, tool, record)
            if ctx is None:
                return AdmitOutcome(record.id, AdmitDecision.DENY)
            invocation = await tool.build(record.args, ctx)
        except Exception as exc:  # noqa: BLE001
            return AdmitOutcome(record.id, AdmitDecision.DENY, f"Tool build error: {exc}")

        context = TurnContext(
            agent=agent,
            system_prompt=agent.persona,
            messages=await self.context.stores.messages.list_for_thread(
                payload.agent_id, payload.thread_id
            ),
            thread_id=payload.thread_id,
            turn_id=record.turn_id,
            turn_index=record.turn_index,
        )
        if await self._preparing(record) is None:
            return AdmitOutcome(record.id, AdmitDecision.DENY)
        decision = await _tool_decision(tool, record, invocation, context)
        if decision.kind == ToolDecisionKind.EXECUTE:
            return AdmitOutcome(record.id, AdmitDecision.EXECUTE)
        if decision.kind == ToolDecisionKind.AWAIT_HUMAN:
            if not payload.allow_wait:
                return AdmitOutcome(
                    record.id, AdmitDecision.DENY, "Human approval requires a durable workflow"
                )
            request = decision.wait_request
            return AdmitOutcome(
                record.id,
                AdmitDecision.AWAIT_HUMAN,
                decision.reason or invocation.get_description(),
                request.to_dict() if request is not None else None,
            )
        return AdmitOutcome(record.id, AdmitDecision.DENY, decision.reason or "Tool call denied")

    @activity.defn(name=ActivityName.EXECUTE_TOOL)
    async def execute_tool(self, payload: ExecuteInput) -> ExecuteOutcome:
        """Execute and persist one previously admitted tool call."""
        async with heartbeating():
            record = await self._load(payload)
            if record is None:
                return ExecuteOutcome(payload.tool_call_id, ExecuteStatus.FAILED)
            if record.status in tool_groups.TERMINAL:
                return _outcome_from_record(record)
            if record.status != ToolCallStatus.RUNNING:
                return ExecuteOutcome(record.id, ExecuteStatus.FAILED)

            permitted = await self._offered(record)
            try:
                agent, tool, policy = await self._resolve(record, permitted)
            except Exception as exc:  # noqa: BLE001 -- application resolver
                setup = await self._claim(record, retry_safe=False)
                if not setup:
                    return await self._observed(record)
                return await self._settle(record, setup, ToolResult.fail(f"execute_error: {exc}"))

            setup = await self._claim(
                record, retry_safe=getattr(tool, "retry_safe", False) is True
            )
            if not setup:
                return await self._observed(record)
            try:
                ctx = await self._call_context(
                    agent, tool, record, payload.context, invocation_token=setup.token
                )
                if ctx is None:
                    return await self._observed(record)
                with calling(ctx):
                    invocation = await tool.build(record.args, ctx)
            except Exception as exc:  # noqa: BLE001
                return await self._settle(
                    record, setup, ToolResult.fail(f"Tool build error: {exc}")
                )

            invoking = await self._begin(agent, tool, policy, record, setup)
            if isinstance(invoking, ExecuteOutcome):
                return invoking
            try:
                with calling(ctx):
                    result = await invocation.execute()
                result = await self._materialise(agent, record, ctx, result, invoking)
            except Exception as exc:  # noqa: BLE001 -- the effect may already have happened
                result = ToolResult.fail(f"Tool execution error: {exc}")
                return await self._settle(record, invoking, result, uncertain=True)
            return await self._settle(record, invoking, result)

    async def _begin(
        self,
        agent: AgentDefinition,
        tool: Tool,
        policy: str,
        record: ToolCallRecord,
        setup: effects.ToolEffect,
    ) -> effects.ToolEffect | ExecuteOutcome:
        """Return directly to the invocation with no await after the last policy check."""
        invoking = await effects.begin(self.context.stores, record, setup)
        if not invoking:
            return await self._observed(record)
        try:
            self._check_policy(agent, tool, policy)
        except Exception:  # noqa: BLE001 -- a dynamic tool schema can fail
            return await self._settle(
                record, invoking, ToolResult.fail("Tool definition changed during setup")
            )
        return invoking

    async def _claim(
        self, record: ToolCallRecord, *, retry_safe: bool, decision_id: str | None = None
    ) -> effects.ToolEffect | None:
        return await effects.claim(
            self.context.stores,
            record,
            expected=record.status,
            attempt=attempt(),
            retry_safe=retry_safe,
            interrupted=TOOL_INTERRUPTED,
            decision_id=decision_id,
        )

    async def _observed(self, record: ToolCallRecord) -> ExecuteOutcome:
        """A duplicate waits for the winner only within its own activity budget."""
        outcome = await self._observe_once(record)
        if outcome is not None:
            return outcome
        info = bound_activity()
        if info is None:
            return ExecuteOutcome(record.id, ExecuteStatus.PENDING)
        now = datetime.now(UTC)
        remaining = min(
            (
                (limit - (now - start)).total_seconds()
                for start, limit in (
                    (info.started_time, info.start_to_close_timeout),
                    (info.scheduled_time, info.schedule_to_close_timeout),
                )
                if limit is not None
            ),
            default=0.0,
        )
        # A timeout remains an activity failure. The workflow must not
        # finalize a group on the strength of the loser's return value.
        budget = asyncio.timeout(remaining)
        try:
            async with budget:
                while True:
                    await asyncio.sleep(0.25)
                    outcome = await self._observe_once(record)
                    if outcome is not None:
                        return outcome
        except TimeoutError:
            if budget.expired():
                raise TimeoutError("deadline expired waiting for an active tool attempt") from None
            raise

    async def _observe_once(self, record: ToolCallRecord) -> ExecuteOutcome | None:
        """Check the claim and call together. Never poll a retired attempt."""
        stores = self.context.stores
        failed = ExecuteOutcome(record.id, ExecuteStatus.FAILED)
        async with stores.thread_transaction(record.agent_id, record.thread_id) as tx:
            try:
                current = await tx.tool_calls.get(record.id)
            except KeyError:
                return failed
            if effects.operation_id(current) != effects.operation_id(
                record
            ) or not await worker_owns_run(tx, record.run_id):
                return failed
            if current.status in tool_groups.TERMINAL:
                return _outcome_from_record(current)
            claim = await effects.lookup(tx, record.id)
            if (
                not claim
                or claim.state not in (effects.EffectState.PREPARING, effects.EffectState.INVOKING)
                or claim.operation_id != effects.operation_id(record)
                or claim.expected != record.status
                or not await effects.writable(tx, record, record.status)
                or not await offered(tx, current)
            ):
                return failed
        return None

    async def _settle(
        self,
        record: ToolCallRecord,
        effect: effects.ToolEffect,
        result: ToolResult,
        *,
        uncertain: bool = False,
    ) -> ExecuteOutcome:
        stores = self.context.stores
        if not await effects.finish(stores, record, effect, result, uncertain=uncertain):
            return await self._observed(record)
        thread = await stores.threads.get(record.agent_id, record.thread_id)
        events = self.context.events(
            thread, run_id=record.run_id, turn_id=record.turn_id, turn_index=record.turn_index
        )
        if effect.expected == ToolCallStatus.WAITING:
            await events.on_tool_resolved(record.id, result, record.turn_id)
        else:
            await events.on_tool_result(record.id, result, record.turn_id)
        return _outcome(record.id, result)

    async def _preparing(
        self, record: ToolCallRecord, token: str | None = None
    ) -> AgentThread | None:
        """Recheck a claim after resolver or sandbox work before calling application code."""
        async with self.context.stores.thread_transaction(record.agent_id, record.thread_id) as tx:
            if not await effects.writable(tx, record, record.status):
                return None
            if token is not None:
                effect = await effects.lookup(tx, record.id)
                if (
                    not effect
                    or effect.token != token
                    or effect.state != effects.EffectState.PREPARING
                ):
                    return None
            return await tx.threads.get(record.agent_id, record.thread_id)

    async def _call_context(
        self,
        agent: AgentDefinition,
        tool: object,
        record: ToolCallRecord,
        context: Mapping[str, Any] | None = None,
        *,
        invocation_token: str | None = None,
    ) -> CallContext | None:
        """What the tool is being built for. The sandbox is opened only for tools
        that declared they need it, so a plain tool never waits on one."""
        thread = await self._preparing(record, invocation_token)
        if thread is None:
            return None
        sandbox = None
        if getattr(tool, "needs_sandbox", False):
            sandbox = await self.context.sandbox_for(agent, thread, run_id=record.run_id)
            thread = await self._preparing(record, invocation_token)
            if thread is None:
                return None
        return CallContext(
            agent_id=record.agent_id,
            thread_id=record.thread_id,
            run_id=record.run_id,
            tool_call_id=record.id,
            turn_id=record.turn_id,
            operation_id=effects.operation_id(record),
            invocation_token=invocation_token,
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
        effect: effects.ToolEffect,
    ) -> ToolResult:
        """Store the deliverables a terminal result names, and attach their refs.

        Any terminal result may list ``deliverables`` (workspace paths); the
        ``finish`` tool is the explicit way to do it. A missing file or sink is
        the tool's failure, and not terminal, so the model can correct it.
        """
        # A tool may reuse its result object. Only the runtime may attach
        # stored references, and a failed tool cannot end the group.
        metadata = dict(result.metadata)
        metadata.pop(MetadataKey.ARTIFACTS, None)
        if not result.is_success() or metadata.get(MetadataKey.TERMINAL) is not True:
            metadata.pop(MetadataKey.TERMINAL, None)
        result = replace(result, metadata=metadata)
        if MetadataKey.TERMINAL not in metadata:
            return result
        try:
            paths = deliverable_paths(metadata.get(MetadataKey.DELIVERABLES, []))
        except ValueError as error:
            return ToolResult.fail(str(error))
        if not paths:
            return result
        if not await effects.owns_invocation(self.context.stores, record, effect):
            return ToolResult.fail("Tool invocation superseded")
        if self.context.artifact_sink is None:
            failed = ToolResult.fail(
                "deliverables were listed but the worker has no artifact sink"
            )
            failed.metadata = {
                k: v for k, v in result.metadata.items() if k != MetadataKey.TERMINAL
            }
            return failed
        sandbox = ctx.sandbox
        if sandbox is None:
            thread = await self.context.stores.threads.get(record.agent_id, record.thread_id)
            sandbox = await self.context.sandbox_for(agent, thread, run_id=record.run_id)
        refs: list[dict[str, object]] = []
        for path in paths:
            try:
                data = await sandbox.read(path)
            except Exception as exc:  # noqa: BLE001 -- the path is the model's claim
                failed = ToolResult.fail(f"deliverable {path!r} could not be read: {exc}")
                failed.metadata = {
                    k: v for k, v in result.metadata.items() if k != MetadataKey.TERMINAL
                }
                return failed
            mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
            name = path.rsplit("/", 1)[-1]
            if not await effects.owns_invocation(self.context.stores, record, effect):
                return ToolResult.fail("Tool invocation superseded")
            ref = await self.context.artifact_sink.save(record.thread_id, name, data, mime)
            refs.append(ref.to_dict())
        result.metadata[MetadataKey.ARTIFACTS] = refs
        return result

    @activity.defn(name=ActivityName.RESOLVE_TOOL)
    async def resolve_tool(self, payload: ResolveToolInput) -> ExecuteOutcome:
        """Deliver exactly one decision to the waiting call's callback."""
        async with heartbeating():
            return await self._deliver_decision(payload)

    async def _deliver_decision(self, payload: ResolveToolInput) -> ExecuteOutcome:
        record = await self._load(payload)
        chosen = payload.resolution
        if record is None or (chosen and chosen.tool_call_id != record.id):
            return ExecuteOutcome(payload.tool_call_id, ExecuteStatus.FAILED)
        if record.status in tool_groups.TERMINAL:
            return _outcome_from_record(record)
        if record.status != ToolCallStatus.WAITING:
            return ExecuteOutcome(record.id, ExecuteStatus.FAILED)

        try:
            resolution = (
                ToolResolution(chosen.approved, chosen.answer, chosen.payload).checked()
                if chosen
                else None
            )
        except ValueError:
            return ExecuteOutcome(record.id, ExecuteStatus.FAILED)
        # A setup retry must carry the same decision. A timeout cannot replace an approval.
        permitted = await self._offered(record)
        decision = json.dumps(resolution.to_dict() if resolution else None, sort_keys=True)
        setup = await self._claim(
            record, retry_safe=False, decision_id=sha256(decision.encode()).hexdigest()
        )
        if not setup:
            return await self._observed(record)
        if resolution is None:
            return await self._settle(
                record, setup, ToolResult.fail("Deferred tool resolution timed out")
            )
        try:
            agent, tool, policy = await self._resolve(record, permitted)
            callback = getattr(tool, "on_resolve", None)
            ctx = (
                await self._call_context(agent, tool, record, invocation_token=setup.token)
                if callable(callback)
                else None
            )
            if callable(callback) and ctx is None:
                return await self._observed(record)
        except Exception as exc:  # noqa: BLE001 -- setup failed before the callback
            return await self._settle(record, setup, ToolResult.fail(f"on_resolve failed: {exc}"))

        invoking = await self._begin(agent, tool, policy, record, setup)
        if isinstance(invoking, ExecuteOutcome):
            return invoking
        try:
            if ctx is not None:
                resolve = cast(ToolResolve, tool).on_resolve
                with calling(ctx):
                    if "ctx" in inspect.signature(resolve).parameters:
                        result = await cast(Any, resolve)(record, resolution, ctx=ctx)
                    else:
                        result = await resolve(record, resolution)
                result = await self._materialise(agent, record, ctx, result, invoking)
            else:
                result = ToolResult.ok(resolution.default_output())
        except Exception as exc:  # noqa: BLE001 -- approval may have invoked a function
            return await self._settle(
                record, invoking, ToolResult.fail(f"on_resolve failed: {exc}"), uncertain=True
            )
        return await self._settle(record, invoking, result)

    @activity.defn(name=ActivityName.FINALIZE_TOOL_GROUP)
    async def finalize_tool_group(self, group_id: ToolGroupInput | str) -> bool | None:
        """True if the cancellation activity must close and repair this group."""
        return await tool_groups.publish(self.context.stores, group_id)


def _admission_from_record(record: ToolCallRecord) -> AdmitOutcome:
    if record.status == ToolCallStatus.RUNNING:
        return AdmitOutcome(record.id, AdmitDecision.EXECUTE)
    if record.status == ToolCallStatus.WAITING:
        return AdmitOutcome(
            record.id, AdmitDecision.AWAIT_HUMAN, record.prompt, record.wait_request
        )
    reason = _result_from_record(record).error
    return AdmitOutcome(record.id, AdmitDecision.DENY, reason)


def _owns_call(
    payload: AdmitInput | ExecuteInput | ResolveToolInput, record: ToolCallRecord
) -> bool:
    return (payload.agent_id, payload.thread_id, payload.run_id) == (
        record.agent_id,
        record.thread_id,
        record.run_id,
    )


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
        status=(ExecuteStatus.COMPLETED if result.is_success() else ExecuteStatus.FAILED).value,
        terminal=result.is_success() and result.metadata.get(MetadataKey.TERMINAL) is True,
    )


def _outcome_from_record(record: ToolCallRecord) -> ExecuteOutcome:
    if record.status != ToolCallStatus.COMPLETED or (
        isinstance(record.result, dict) and record.result.get("status") == "cancelled"
    ):
        return ExecuteOutcome(record.id, ExecuteStatus.FAILED)
    return _outcome(record.id, _result_from_record(record))
