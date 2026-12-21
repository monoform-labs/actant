"""Activities that admit, execute, resolve, and finalize tool calls."""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from collections.abc import Mapping
from typing import Any, cast

from temporalio import activity

from actant.agents import AgentDefinition
from actant.infra.temporal import heartbeating
import actant.runtime.effects as effects
import actant.runtime.tool_access as tool_access
import actant.runtime.temporal.activities.deliverables as deliverables
import actant.runtime.temporal.activities.tool_groups as tool_groups
from actant.infra.json_values import fingerprint
from actant.runtime.temporal.activities.context import ActivityContext, PreparedCall
from actant.runtime.tool_grants import (
    Grant,
    contract,
    remember_admission,
    workspace_configuration,
)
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
from actant.tools.base import MetadataKey, Tool, ToolInvocation, ToolResult, calling
from actant.tools.calls import ToolCallRecord, ToolCallStatus
from actant.tools.function import FunctionTool, FunctionToolInvocation
from actant.tools.service import ServiceInvocation, ServiceTool


#: The result of a call whose worker was lost while it ran, when its tool is not
#: ``retry_safe``: the model decides what to do, knowing the effect is uncertain.
TOOL_INTERRUPTED = (
    "interrupted: the worker running this call stopped before it returned, so it may or "
    "may not have taken effect. Check for its effect before calling it again."
)


class _Refusal(ValueError):
    """A fixed, model-visible runtime explanation for denying a call."""


class ToolActivities:
    """Activities for one parallel tool group."""

    def __init__(self, context: ActivityContext) -> None:
        self.context = context

    async def _load(
        self, payload: AdmitInput | ExecuteInput | ResolveToolInput
    ) -> tuple[ToolCallRecord | None, Grant | None]:
        """Observe the call and its winning offer together. Never keep this view across a callback."""
        async with self.context.stores.thread_transaction(
            payload.agent_id, payload.thread_id
        ) as tx:
            seen = await tool_access.observe(tx, payload.run_id, payload.tool_call_id)
            if not seen:
                return None, None
            record = seen.record
            if not seen.writable or record.status in tool_groups.TERMINAL:
                return record, None
            if isinstance(payload, ExecuteInput) and record.status != ToolCallStatus.RUNNING:
                return record, None
            if isinstance(payload, ResolveToolInput) and record.status != ToolCallStatus.WAITING:
                return record, None
            return record, await seen.grant(tx)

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
        record, permitted = await self._load(payload)
        if record is None:
            return AdmitOutcome(payload.tool_call_id, AdmitDecision.DENY)
        if record.status != ToolCallStatus.REQUESTED:
            if record.status not in tool_groups.TERMINAL and not permitted:
                return AdmitOutcome(record.id, AdmitDecision.DENY)
            return _admission_from_record(record)
        grant = None
        try:
            agent, tool, policy = await self._resolve(record, permitted)
            outcome, grant = await self._classify(payload, record, agent, tool, policy, permitted)
            self._check_policy(agent, tool, policy)
        except _Refusal as error:
            outcome = AdmitOutcome(record.id, AdmitDecision.DENY, str(error))
        except Exception:  # noqa: BLE001 -- application code
            outcome = AdmitOutcome(record.id, AdmitDecision.DENY, "admission_error")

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
            seen = await tool_access.observe(tx, payload.run_id, payload.tool_call_id)
            if seen is None:
                return AdmitOutcome(record.id, AdmitDecision.DENY)
            if not seen.matches(record, ToolCallStatus.REQUESTED):
                if seen.record.status not in tool_groups.TERMINAL and not await seen.grant(tx):
                    return AdmitOutcome(record.id, AdmitDecision.DENY)
                return _admission_from_record(seen.record)
            if await seen.grant(tx) != permitted:
                return AdmitOutcome(record.id, AdmitDecision.DENY)
            if not await tx.tool_calls.update_status(
                record.id,
                status,
                result=result.to_dict() if result else None,
                prompt=prompt,
                wait_request=outcome.wait_request,
            ):
                return _admission_from_record(await tx.tool_calls.get(record.id))
            if status in (ToolCallStatus.RUNNING, ToolCallStatus.WAITING):
                if grant is None:
                    raise ValueError("tool admission missing its grant")
                await remember_admission(tx, record.id, grant)
            thread = seen.thread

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

    @staticmethod
    def _check_policy(agent: AgentDefinition, tool: Tool, expected: str | None) -> str:
        observed = contract(tool, agent=agent)
        if (expected is not None and expected != observed) or agent.allowed_tool(
            tool.name
        ) is not tool:
            raise ValueError("tool definition changed during the request")
        return observed

    async def _resolve(
        self, record: ToolCallRecord, permitted: Grant | None
    ) -> tuple[AgentDefinition, Tool, str]:
        if not permitted:
            raise _Refusal("Tool was not offered for this request")
        agent = await self.context.agent(record.agent_id, record.thread_id)
        tool = agent.allowed_tool(record.name)
        if tool is None:
            raise _Refusal("Tool not found")
        # A fresh local run has no shared service operation ID with the lost run.
        if retried_host() and (
            isinstance(tool, ServiceTool) or getattr(tool, "retry_safe", False) is not True
        ):
            raise _Refusal("a retried hosting activity requires a retry_safe tool")
        return agent, tool, self._check_policy(agent, tool, permitted.contract)

    async def _classify(
        self,
        payload: AdmitInput,
        record: ToolCallRecord,
        agent: AgentDefinition,
        tool: Tool,
        policy: str,
        permitted: Grant | None,
    ) -> tuple[AdmitOutcome, Grant | None]:
        try:
            ctx = await self._call_context(agent, tool, record, grant=permitted)
            if ctx is None:
                return AdmitOutcome(record.id, AdmitDecision.DENY), None
            invocation = await tool.build(record.args, ctx)
            if isinstance(tool, FunctionTool) and not isinstance(
                invocation, FunctionToolInvocation
            ):
                raise ValueError("missing validated function arguments")
            if isinstance(tool, ServiceTool) and not isinstance(invocation, ServiceInvocation):
                raise ValueError("missing validated service arguments")
            key = (
                invocation.argument_key()
                if isinstance(invocation, (FunctionToolInvocation, ServiceInvocation))
                else None
            )
        except Exception:  # noqa: BLE001
            return AdmitOutcome(
                record.id,
                AdmitDecision.DENY,
                "Tool build error. Check the arguments and tool configuration.",
            ), None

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
        await ctx.check_workspace(self.context)
        if await self._preparing(record, permitted) is None:
            return AdmitOutcome(record.id, AdmitDecision.DENY), None
        decision = ToolDecision.checked(await _tool_decision(tool, record, invocation, context))
        if (
            isinstance(invocation, (FunctionToolInvocation, ServiceInvocation))
            and invocation.argument_key() != key
        ):
            raise ValueError("admission changed the validated arguments")
        grant = Grant(policy, key, ctx.workspace.key if ctx.workspace else None)
        if decision.kind == ToolDecisionKind.EXECUTE:
            return AdmitOutcome(record.id, AdmitDecision.EXECUTE), grant
        if decision.kind == ToolDecisionKind.AWAIT_HUMAN:
            if not payload.allow_wait:
                return AdmitOutcome(
                    record.id, AdmitDecision.DENY, "Human approval requires a durable workflow"
                ), None
            request = decision.wait_request
            return AdmitOutcome(
                record.id,
                AdmitDecision.AWAIT_HUMAN,
                decision.reason,
                request.to_dict() if request is not None else None,
            ), grant
        return AdmitOutcome(
            record.id, AdmitDecision.DENY, decision.reason or "Tool call denied"
        ), None

    @activity.defn(name=ActivityName.EXECUTE_TOOL)
    async def execute_tool(self, payload: ExecuteInput) -> ExecuteOutcome:
        """Execute and persist one previously admitted tool call."""
        async with heartbeating():
            record, permitted = await self._load(payload)
            if record is None:
                return ExecuteOutcome(payload.tool_call_id, ExecuteStatus.FAILED)
            if record.status in tool_groups.TERMINAL:
                return _outcome_from_record(record)
            if record.status != ToolCallStatus.RUNNING:
                return ExecuteOutcome(record.id, ExecuteStatus.FAILED)

            try:
                agent, tool, policy = await self._resolve(record, permitted)
            except Exception as exc:  # noqa: BLE001 -- application resolver
                reason = (
                    str(exc) if isinstance(exc, _Refusal) else "execute_error. Tool unavailable."
                )
                setup = await self._claim(record, retry_safe=False)
                if not setup:
                    return await self._observed(record)
                return await self._settle(record, setup, ToolResult.fail(reason))

            setup = await self._claim(
                record, retry_safe=getattr(tool, "retry_safe", False) is True
            )
            if not setup:
                return await self._observed(record)
            try:
                recovering = setup.prior_invocation and isinstance(tool, ServiceTool)
                if (
                    recovering
                    and getattr(tool, "needs_sandbox", False)
                    and (not permitted or not permitted.workspace)
                ):
                    raise ValueError("recovery requires the admitted service workspace")
                ctx = await self._call_context(
                    agent,
                    tool,
                    record,
                    payload.context,
                    invocation_token=setup.token,
                    grant=permitted,
                )
                if ctx is None:
                    return await self._observed(record)
                if recovering:
                    target = setup.operation_id
                    if setup.publication is None:
                        # No prior effect receipt. Older workers used these two fields.
                        if ":" in record.thread_id or ":" in record.id:
                            raise ValueError("ambiguous legacy service id")
                        target = f"{record.thread_id}:{record.id}"
                    ctx = replace(ctx, resume_service_id=target)
                with calling(ctx):
                    invocation = await tool.build(record.args, ctx)
            except Exception:  # noqa: BLE001
                return await self._settle(
                    record,
                    setup,
                    ToolResult.fail(
                        "Tool build error. Check the arguments and tool configuration."
                    ),
                )

            invoking = await self._begin(agent, tool, policy, record, setup, ctx, permitted)
            if isinstance(invoking, ExecuteOutcome):
                return invoking
            try:
                with calling(ctx):
                    result = await invocation.execute()
                result = await deliverables.publish(
                    self.context, agent, record, ctx, result, invoking
                )
            except Exception:  # noqa: BLE001 -- the effect may already have happened
                result = ToolResult.fail("Tool execution error. Check the effect before retrying.")
                return await self._settle(record, invoking, result, uncertain=True)
            return await self._settle(record, invoking, result)

    async def _begin(
        self,
        agent: AgentDefinition,
        tool: Tool,
        policy: str,
        record: ToolCallRecord,
        setup: effects.ToolEffect,
        ctx: PreparedCall | None,
        permitted: Grant | None,
    ) -> effects.ToolEffect | ExecuteOutcome:
        """Return directly to the invocation with no await after the last policy check."""
        try:
            if ctx is not None:
                await ctx.check_workspace(self.context)
        except Exception:  # noqa: BLE001 -- a failed check cannot authorize execution
            return await self._settle(
                record, setup, ToolResult.fail("Workspace unavailable after setup")
            )
        if not permitted:
            return await self._observed(record)
        invoking = await effects.begin(
            self.context.stores, record, setup, expected_grant=permitted
        )
        if not invoking:
            return await self._observed(record)
        try:
            self._check_policy(agent, tool, policy)
            if (
                ctx
                and ctx.workspace
                and (not ctx.sandbox or ctx.sandbox.id != ctx.workspace.provider_id)
            ):
                raise ValueError("workspace handle changed")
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
            seen = await tool_access.observe(tx, record.run_id, record.id)
            if not seen or effects.operation_id(seen.record) != effects.operation_id(record):
                return failed
            if seen.record.status in tool_groups.TERMINAL:
                return _outcome_from_record(seen.record)
            claim = await effects.lookup(tx, record.id)
            if (
                not claim
                or claim.state not in (effects.EffectState.PREPARING, effects.EffectState.INVOKING)
                or claim.operation_id != effects.operation_id(record)
                or claim.expected != record.status
                or not seen.matches(record, record.status)
                or not await seen.grant(tx)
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
        self, record: ToolCallRecord, permitted: Grant | None, token: str | None = None
    ) -> AgentThread | None:
        """Recheck a claim after resolver or sandbox work before calling application code."""
        async with self.context.stores.thread_transaction(record.agent_id, record.thread_id) as tx:
            seen = await tool_access.observe(tx, record.run_id, record.id)
            if (
                not seen
                or not seen.matches(record, record.status)
                or permitted is None
                or await seen.grant(tx) != permitted
            ):
                return None
            if token is not None:
                effect = await effects.lookup(tx, record.id)
                if (
                    not effect
                    or effect.token != token
                    or effect.state != effects.EffectState.PREPARING
                ):
                    return None
            return seen.thread

    async def _call_context(
        self,
        agent: AgentDefinition,
        tool: object,
        record: ToolCallRecord,
        context: Mapping[str, Any] | None = None,
        *,
        invocation_token: str | None = None,
        grant: Grant | None = None,
    ) -> PreparedCall | None:
        """What the tool is being built for. The sandbox is opened only for tools
        that declared they need it, so a plain tool never waits on one."""
        thread = await self._preparing(record, grant, invocation_token)
        if thread is None:
            return None
        sandbox = None
        workspace = None
        if getattr(tool, "needs_sandbox", False):
            expected = grant.workspace if grant else None
            sandbox, workspace = await self.context.borrow_sandbox(
                agent, thread, run_id=record.run_id, workspace=expected
            )
            if expected is not None and (not workspace or workspace.key != expected):
                raise RuntimeError("admitted workspace changed")
            thread = await self._preparing(record, grant, invocation_token)
            if thread is None:
                return None
        return PreparedCall(
            configuration=fingerprint(workspace_configuration(agent)),
            workspace=workspace,
            agent_id=record.agent_id,
            thread_id=record.thread_id,
            run_id=record.run_id,
            tool_call_id=record.id,
            turn_id=record.turn_id,
            operation_id=effects.operation_id(record),
            invocation_token=invocation_token,
            admitted_arguments=grant.arguments if grant else None,
            sandbox=sandbox,
            sandbox_access=None
            if sandbox is None
            else thread.sandbox_access or agent.sandbox_access,
            parent_thread_id=thread.parent_thread_id,
            context=context or {},
            asset_store=self.context.asset_store,
        )

    @activity.defn(name=ActivityName.RESOLVE_TOOL)
    async def resolve_tool(self, payload: ResolveToolInput) -> ExecuteOutcome:
        """Deliver exactly one decision to the waiting call's callback."""
        async with heartbeating():
            return await self._deliver_decision(payload)

    async def _deliver_decision(self, payload: ResolveToolInput) -> ExecuteOutcome:
        record, permitted = await self._load(payload)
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
                await self._call_context(
                    agent, tool, record, invocation_token=setup.token, grant=permitted
                )
                if callable(callback)
                else None
            )
            if callable(callback) and ctx is None:
                return await self._observed(record)
        except Exception as exc:  # noqa: BLE001 -- setup failed before the callback
            reason = str(exc) if isinstance(exc, _Refusal) else "on_resolve failed during setup."
            return await self._settle(record, setup, ToolResult.fail(reason))

        invoking = await self._begin(agent, tool, policy, record, setup, ctx, permitted)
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
                result = await deliverables.publish(
                    self.context, agent, record, ctx, result, invoking
                )
            else:
                result = ToolResult.ok(resolution.default_output())
        except Exception:  # noqa: BLE001 -- approval may have invoked a function
            return await self._settle(
                record,
                invoking,
                ToolResult.fail("on_resolve failed. Check the effect before retrying."),
                uncertain=True,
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
