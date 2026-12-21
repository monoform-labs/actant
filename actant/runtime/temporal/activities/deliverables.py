"""Publish terminal deliverables one at a time under the invoking worker's claim."""

from dataclasses import replace
from hashlib import sha256
import mimetypes

from actant.agents import AgentDefinition
from actant.infra.sandbox.base import ArtifactRef
from actant.infra.sandbox.store import snapshot as snapshot_spec
from actant.infra.json_values import fingerprint
from actant.runtime.tool_grants import workspace_configuration
import actant.runtime.effects as effects
from actant.runtime.temporal.activities.context import ActivityContext, PreparedCall
from actant.runtime.tool_results import snapshot
from actant.tools.base import MetadataKey, ToolResult
from actant.tools.calls import ToolCallRecord
from actant.tools.finish import deliverable_paths


def _reference(reply: ArtifactRef, sent: effects.SaveIntent, seen: set[str]) -> ArtifactRef:
    if not isinstance(reply, ArtifactRef):
        raise ValueError("expected an artifact reference")
    # Copy the actual fields. Never dispatch through a sink-defined serializer.
    ref = ArtifactRef(reply.name, reply.uri, reply.mime, reply.size)
    if (
        type(ref.name) is not str
        or type(ref.mime) is not str
        or type(ref.size) is not int
        or (ref.name, ref.mime, ref.size) != (sent.name, sent.mime, sent.size)
        or type(ref.uri) is not str
        or not ref.uri.strip()
        or not ref.uri.isprintable()
        or ref.uri in seen
    ):
        raise ValueError("invalid or conflicting artifact reference")
    seen.add(ref.uri)
    return ref


def _failure(result: ToolResult, reason: str) -> ToolResult:
    failed = ToolResult.fail(reason)
    failed.metadata = {k: v for k, v in result.metadata.items() if k != MetadataKey.TERMINAL}
    return failed


async def publish(
    context: ActivityContext,
    agent: AgentDefinition,
    record: ToolCallRecord,
    ctx: PreparedCall,
    result: ToolResult,
    effect: effects.ToolEffect,
) -> ToolResult:
    """Return a fresh result with only references acknowledged by this sink."""
    result = snapshot(result)
    metadata = result.metadata
    if MetadataKey.TERMINAL not in metadata:
        return result
    try:
        paths = deliverable_paths(metadata.get(MetadataKey.DELIVERABLES, []))
    except ValueError as error:
        return ToolResult.fail(str(error))
    if not paths:
        return result
    sink = context.artifact_sink
    if sink is None:
        return _failure(result, "deliverables were listed but the worker has no artifact sink")
    sandbox = ctx.sandbox
    if sandbox is None:
        if not await effects.owns_invocation(context.stores, record, effect):
            return ToolResult.fail("Tool invocation superseded")
        thread = await context.stores.threads.get(record.agent_id, record.thread_id)
        if fingerprint(workspace_configuration(agent)) != ctx.configuration:
            return _failure(result, "Workspace settings changed before publication")
        if agent.sandbox is not None:
            agent = replace(agent, sandbox=snapshot_spec(agent.sandbox))
        sandbox, workspace = await context.borrow_sandbox(agent, thread, run_id=record.run_id)
        ctx = replace(ctx, sandbox=sandbox, workspace=workspace)

    refs: list[dict[str, object]] = []
    seen: set[str] = set()
    for path in paths:
        if not await effects.owns_invocation(context.stores, record, effect):
            return ToolResult.fail("Tool invocation superseded")
        try:
            await ctx.check_workspace(context)
            data = await sandbox.read(path)
            await ctx.check_workspace(context)
            if not isinstance(data, bytes):
                raise TypeError("expected file bytes")
        except Exception:  # noqa: BLE001 -- provider messages may contain local paths or credentials
            return _failure(result, f"deliverable {path!r} could not be read")
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        name = path.rsplit("/", 1)[-1]
        intent = effects.SaveIntent(name, len(data), mime, sha256(data).hexdigest())
        if not await effects.authorize_save(context.stores, record, effect, intent):
            return ToolResult.fail("Deliverable publication is no longer authorized")
        try:
            reply = await sink.save(record.thread_id, name, data, mime)
            refs.append(_reference(reply, intent, seen).to_dict())
        except Exception:  # noqa: BLE001 -- the durable intent now needs external review
            return _failure(
                result, "Artifact save could not be verified. Check storage before retrying."
            )
    result.metadata[MetadataKey.ARTIFACTS] = refs
    return result
