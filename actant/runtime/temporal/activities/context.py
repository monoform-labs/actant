"""Dependencies shared by worker-bound Temporal activities."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping

from temporalio.exceptions import ApplicationError

from actant.agents import AgentDefinition
from actant.infra.assets import AssetContext, AssetResolver, AssetStore
from actant.llm.assets import prepare_messages
from actant.runtime.compaction import drop_oldest_images
from actant.runtime.events.publisher import EventSink
from actant.runtime.events.publisher import ScopedEventSink
from actant.runtime.events.runtime import RuntimeEvents
from actant.llm.base import LLMClient
from actant.llm.messages import Message
from actant.runtime.completion import RunCompletionHandler
from actant.runtime.gate import TurnGate
from actant.runtime.interfaces.stores import RuntimeStores
from actant.runtime.subagents import Threads
from actant.runtime.types.threads import AgentThread
from actant.infra.sandbox.base import ArtifactSink, Sandbox
from actant.infra.sandbox.registry import SandboxRegistry

AgentResolver = Callable[[str, str], Awaitable[AgentDefinition]]

MessagePreprocessor = Callable[[list[Message]], Awaitable[list[Message]]]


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
        artifact_sink: ArtifactSink | None = None,
        compaction_instructions: str = "",
        summarizers: Mapping[str, LLMClient] | None = None,
        runtime: Threads | None = None,
    ) -> None:
        # Set when ``AgentRuntime`` runs the worker: what starts, stops and wakes other threads.
        self.runtime = runtime
        self.stores = stores
        self.resolve_agent = resolve_agent
        self.assets = assets
        # Where tools store media they receive (a sandbox's images), read back by ``assets``.
        self.asset_store = asset_store
        self.event_sink = event_sink
        self.message_preprocessor = message_preprocessor
        self.run_completion_handler = run_completion_handler
        self.turn_gate = turn_gate
        self.sandboxes = sandboxes
        self.artifact_sink = artifact_sink
        # Appended to the built-in prompt of context compaction's summary call.
        self.compaction_instructions = compaction_instructions
        # Model clients a compaction may summarize on (``CompactionConfig.summarizer``),
        # by name; each configured as the app wants a summary made (model, effort).
        self.summarizers: Mapping[str, LLMClient] = dict(summarizers or {})

    async def prepare(
        self,
        messages: list[Message],
        agent_id: str,
        thread_id: str,
        run_id: str,
        turn_id: str,
        *,
        max_images: int | None = None,
    ) -> list[Message]:
        """The app's preprocessor, the oldest images past ``max_images`` dropped from
        view, then assets resolved for one model call."""
        if self.message_preprocessor is not None:
            messages = await self.message_preprocessor(messages)
        if max_images is not None:
            messages = drop_oldest_images(messages, max_images)
        return await prepare_messages(
            messages,
            self.assets,
            AssetContext(agent_id, thread_id, run_id, turn_id),
        )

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

    async def sandbox_for(self, agent: AgentDefinition, thread: AgentThread) -> Sandbox:
        """The sandbox the thread names (``AgentThread.sandbox_id``), attached; else its
        own, keyed by its thread id and opened on first use. Refused, not retried, when
        the worker registered no providers, or the thread names none and the agent
        declares no spec."""
        if self.sandboxes is None:
            raise ApplicationError(
                "a tool needs a sandbox but the worker registered no sandbox providers",
                non_retryable=True,
            )
        if thread.sandbox_id is not None:
            return await self.sandboxes.attach(thread.sandbox_id)
        if agent.sandbox is None:
            raise ApplicationError(
                f"agent {agent.id!r} has a tool that needs a sandbox but declares no "
                "AgentDefinition.sandbox",
                non_retryable=True,
            )
        return await self.sandboxes.open(thread.id, agent.sandbox)

    def events(
        self,
        thread: AgentThread,
        *,
        run_id: str | None = None,
        turn_id: str | None = None,
        turn_index: int | None = None,
        stream_interval_s: float = 0,
    ) -> RuntimeEvents:
        return RuntimeEvents(
            thread.id,
            ScopedEventSink(self.event_sink, thread.agent_id, run_id, turn_id, turn_index),
            stream_interval_s=stream_interval_s,
        )
