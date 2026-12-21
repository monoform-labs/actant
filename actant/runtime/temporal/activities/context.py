"""Dependencies shared by worker-bound Temporal activities."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Awaitable, Callable, Mapping

from temporalio.exceptions import ApplicationError

from actant.agents import AgentDefinition
from actant.infra.assets import AssetResolver, AssetStore
from actant.runtime.events.publisher import EventSink
from actant.runtime.events.publisher import ScopedEventSink
from actant.runtime.events.runtime import RuntimeEvents
from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.runtime.completion import RunCompletionHandler
from actant.runtime.gate import TurnGate
from actant.runtime.interfaces.stores import RuntimeStores
import actant.runtime.resources as resources
from actant.runtime.temporal.types import ApplyThreadCancellationInput
from actant.runtime.types.threads import AgentThread
from actant.infra.sandbox.base import ArtifactSink, Sandbox
from actant.infra.sandbox.registry import SandboxBinding, SandboxRegistry, BoundSandbox
from actant.tools.base import CallContext

AgentResolver = Callable[[str, str], Awaitable[AgentDefinition]]

MessagePreprocessor = Callable[[list[Message]], Awaitable[list[Message]]]


@dataclass(frozen=True, kw_only=True)
class PreparedCall(CallContext):
    """The settings at setup and the lease, when the tool requested a live handle."""

    configuration: str = field(repr=False)
    workspace: SandboxBinding | None = field(default=None, repr=False)

    async def check_workspace(self, context: ActivityContext) -> None:
        if self.workspace is not None:
            if context.sandboxes is None or self.sandbox is None:
                raise RuntimeError("workspace unavailable")
            await context.sandboxes.check_binding(self.workspace, self.sandbox)


class ActivityContext:
    """Worker dependencies available to every activity group."""

    def __init__(
        self,
        *,
        stores: RuntimeStores,
        resolve_agent: AgentResolver | None = None,
        assets: AssetResolver | None = None,
        asset_store: AssetStore | None = None,
        event_sink: EventSink | None = None,
        message_preprocessor: MessagePreprocessor | None = None,
        run_completion_handler: RunCompletionHandler | None = None,
        turn_gate: TurnGate | None = None,
        sandboxes: SandboxRegistry | None = None,
        application_workspace: SandboxBinding | None = None,
        artifact_sink: ArtifactSink | None = None,
        compaction_instructions: str = "",
        summarizers: Mapping[str, LLMClient] | None = None,
        cancel_children: Callable[[str], Awaitable[None]] | None = None,
        cancel_descendants: Callable[[ApplyThreadCancellationInput], Awaitable[bool]]
        | None = None,
    ) -> None:
        self.cancel_children = cancel_children
        self.cancel_descendants = cancel_descendants
        self.stores = stores
        self.resolve_agent = resolve_agent
        self.assets = assets
        # Where tools store media they receive (a sandbox's images), read back by ``assets``.
        self.asset_store = asset_store
        self.event_sink = event_sink
        self.message_preprocessor = message_preprocessor
        self.run_completion_handler = run_completion_handler
        self.turn_gate = turn_gate
        if application_workspace is not None and (
            sandboxes is None
            or not isinstance(application_workspace, SandboxBinding)
            or not application_workspace.key
            or not application_workspace.sandbox_id
        ):
            raise ValueError("an application workspace requires its registry and binding")
        self._application_workspace = application_workspace
        self.sandboxes = sandboxes
        self.artifact_sink = artifact_sink
        # Appended to the built-in prompt of context compaction's summary call.
        self.compaction_instructions = compaction_instructions
        # Model clients a compaction may summarize on (``CompactionConfig.summarizer``),
        # by name; each configured as the app wants a summary made (model, effort).
        self.summarizers: Mapping[str, LLMClient] = dict(summarizers or {})

    async def agent(self, agent_id: str, thread_id: str) -> AgentDefinition:
        if self.resolve_agent is None:
            raise ApplicationError("agent resolution is not configured", non_retryable=True)
        try:
            agent = await self.resolve_agent(agent_id, thread_id)
        except KeyError as exc:
            raise ApplicationError(f"Unknown agent: {agent_id}", non_retryable=True) from exc
        if agent.id != agent_id:
            raise ApplicationError("resolver returned a different agent id", non_retryable=True)
        return agent

    async def sandbox_for(
        self, agent: AgentDefinition, thread: AgentThread, *, run_id: str | None = None
    ) -> Sandbox:
        return (await self.borrow_sandbox(agent, thread, run_id=run_id)).handle

    async def borrow_sandbox(
        self,
        agent: AgentDefinition,
        thread: AgentThread,
        *,
        run_id: str | None = None,
        workspace: str | None = None,
    ) -> BoundSandbox:
        """The sandbox the thread names (``AgentThread.sandbox_id``), attached; else its
        own, keyed by its thread id and opened on first use. Refused, not retried, when
        the worker registered no providers, or the thread names none and the agent
        declares no spec."""
        if self.sandboxes is None:
            raise ApplicationError(
                "a tool needs a sandbox but the worker registered no sandbox providers",
                non_retryable=True,
            )
        expected = run_id or thread.active_run_id
        if not expected or expected != thread.active_run_id or agent.id != thread.agent_id:
            raise resources.SandboxUnavailable("sandbox request belongs to another run")
        host = self._application_workspace
        if host is not None:
            if thread.sandbox_id != host.sandbox_id or (
                workspace is not None and workspace != host.key
            ):
                raise resources.SandboxUnavailable(
                    "sandbox differs from the application workspace"
                )
            # The first call is just as constrained as an admitted retry.
            workspace = host.key
        if workspace is not None or thread.sandbox_id is not None:
            sandbox_id, access = thread.sandbox_id, thread.sandbox_access

            async def check() -> None:
                async with self.stores.thread_transaction(thread.agent_id, thread.id) as tx:
                    if not await resources.eligible(tx, expected, sandbox_id, access):
                        raise resources.SandboxUnavailable("sandbox changed owners")

            await check()
            if workspace is not None:
                key = sandbox_id if sandbox_id is not None else thread.id
                live = await self.sandboxes.resume_bound(key, workspace)
                if host is not None and live.binding != host:
                    raise resources.SandboxUnavailable("application workspace changed")
            else:
                assert sandbox_id is not None
                live = await self.sandboxes.attach_bound(sandbox_id)
            await check()
            return live
        if agent.sandbox is None:
            raise ApplicationError(
                f"agent {agent.id!r} has a tool that needs a sandbox but declares no "
                "AgentDefinition.sandbox",
                non_retryable=True,
            )
        async with self.stores.thread_transaction(thread.agent_id, thread.id) as tx:
            owner = await resources.owner_for(tx, expected)
        if owner is None:
            raise resources.SandboxUnavailable("unknown generation for sandbox request")
        return await resources.acquire_bound(
            self.stores, self.sandboxes, owner, agent.sandbox, access=thread.sandbox_access
        )

    def events(
        self,
        thread: AgentThread,
        *,
        run_id: str | None = None,
        turn_id: str | None = None,
        turn_index: int | None = None,
    ) -> RuntimeEvents:
        return RuntimeEvents(
            thread.id,
            ScopedEventSink(
                self.event_sink, thread.agent_id, run_id, turn_id, turn_index, thread_id=thread.id
            ),
        )
