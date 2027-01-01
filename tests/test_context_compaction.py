"""Model-context compaction: one summary call near the real limits, and nothing else.

The rules these hold: no stored message is truncated, rewritten or deleted; the only
reducer is a summary; it fires only when the next request would cross the token fraction
or the image limit; the model then sees system + summary + kept messages + the rows after
the compaction row; and a history recorded without compaction replays unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import replace
from collections.abc import Awaitable, Callable, Sequence

import pytest
from temporalio.client import WorkflowFailureError, WorkflowHistory
from local_temporal import start_temporal
from temporalio.worker import Replayer, Worker

from actant.agents import AgentDefinition
from actant.infra.blocks import BLOCKS, AssetBlock, CompactionBlock, TextBlock
from actant.core import JSONObject
from actant.llm.errors import StreamInterrupted
from actant.llm.messages import Message, ToolCall, ToolCallFunction
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import AgentRuntime
from actant.runtime.compaction import (
    COMPACTION_PROMPT,
    compaction_of,
    compaction_request,
    count_images,
    drop_oldest_images,
    estimate_tokens,
    retained,
    summary_message,
)
from actant.runtime.events.streaming import StreamListener
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities import CompactionActivities, TemporalRuntimeActivities
from actant.runtime.temporal.activities.context import ActivityContext
from actant.runtime.temporal.types import (
    CompactContextInput,
    CompactionTrigger,
    TemporalRuntimeConfig,
    ThreadInput,
)
from actant.runtime.types.threads import RunStatus
from actant.runtime.temporal.workflow import AgentThreadWorkflow, ContextSummaryWorkflow
from actant.settings import CompactionConfig
from actant.tools import RecallImageTool, ToolRegistry, tool
from actant.tools.base import CallContext
from runtime_fixtures import Host, static_agents

_AGENT = "compacting"
_THREAD = "t1"
_PERSONA = "You are careful."
_IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
_WINDOW = CompactionConfig()


@tool
async def note(text: str) -> str:
    """Write something down."""

    return f"noted: {text}"


def _call(text: str, *, input_tokens: int | None = None) -> FakeResponse:
    return FakeResponse(
        tool_calls=[
            ToolCall(
                id=f"tc_{uuid.uuid4().hex[:8]}",
                function=ToolCallFunction("note", f'{{"text": "{text}"}}'),
            )
        ],
        input_tokens=input_tokens,
        output_tokens=10 if input_tokens is not None else None,
    )


def _says(text: str, *, input_tokens: int | None = None) -> FakeResponse:
    return FakeResponse(
        text=text,
        input_tokens=input_tokens,
        output_tokens=10 if input_tokens is not None else None,
    )


class _Events:
    def __init__(self) -> None:
        self.compacted: list[JSONObject] = []

    async def publish(self, channel: str, event: JSONObject) -> None:
        data = event["data"]
        if event["type"] == "context_compacted" and isinstance(data, dict):
            self.compacted.append(data)


class _Setup:
    def __init__(
        self,
        host: Host,
        replies: list[FakeResponse],
        *,
        context_window_tokens: int | None = 10_000,
        max_images_per_request: int | None = None,
        llm: FakeLLM | None = None,
        summarizers: dict[str, FakeLLM] | None = None,
    ) -> None:
        self.llm = llm or FakeLLM(
            replies,
            context_window_tokens=context_window_tokens,
            max_images_per_request=max_images_per_request,
        )
        self.agent = AgentDefinition(
            id=_AGENT,
            name="Compacting",
            persona=_PERSONA,
            llm=self.llm,
            tools=ToolRegistry([note]),
            max_turns_per_thread=6,
        )
        self.agents = {_AGENT: self.agent}
        self.host = host
        self.stores = host.stores
        self.events = _Events()
        self.context = ActivityContext(
            stores=self.stores,
            resolve_agent=static_agents(self.agents),
            event_sink=self.events,
            summarizers=summarizers,
        )
        self.queue: str | None = None

    async def run(
        self,
        content: str | list[dict[str, object]],
        compaction: CompactionConfig | None,
        tag: str | None = None,
    ) -> RunStatus:
        self.agents[_AGENT] = replace(self.agent, context_compaction=compaction)
        if self.queue is None:
            self.queue = await self.host.serve(self.context)
        run = await self.host.run(
            self.queue,
            ThreadInput(_AGENT, _THREAD),
            BLOCKS.validate_python(content) if isinstance(content, list) else content,
            tag=tag,
        )
        return run.status

    async def stored(self) -> list[Message]:
        return await self.stores.messages.list_for_thread(_AGENT, _THREAD)

    async def compactions(self) -> list[tuple[int, CompactionBlock]]:
        return [
            (i, block)
            for i, m in enumerate(await self.stored())
            if (block := compaction_of(m)) is not None
        ]


def _texts(messages: Sequence[Message]) -> list[object]:
    return [
        m.content if isinstance(m.content, str) and m.role != "tool" else m.role for m in messages
    ]


# === when it fires ===


async def test_the_token_fraction_triggers_one_summary_call_within_the_margin(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [
            _call("a", input_tokens=9_500),  # 9,510 of a 10,000 window, plus the tool result
            _says("SUMMARY: noted a; next, answer."),
            _says("done", input_tokens=120),
        ],
    )
    assert await s.run("first", _WINDOW) is RunStatus.IDLE

    system, request, tools = s.llm.calls[1]
    assert (system, tools) == (_PERSONA, [])
    assert _texts(request) == ["first", COMPACTION_PROMPT]
    # The summary's input and its capped output fit the window together.
    max_output = s.llm.max_output_tokens[1]
    assert max_output is not None
    assert estimate_tokens(request, _PERSONA) + max_output <= 10_000

    [(index, block)] = await s.compactions()
    assert (index, block.reason) == (3, "tokens")
    assert block.summary == "SUMMARY: noted a; next, answer."
    assert block.tokens_before > 9_000 > block.tokens_after
    assert s.events.compacted[0]["summary"] == block.summary


async def test_the_image_limit_triggers_and_the_summary_call_stays_under_it(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [_says("two seen", input_tokens=10), _says("SUMMARY"), _says("three")],
        context_window_tokens=1_000_000,
        max_images_per_request=2,
    )
    limits = CompactionConfig()
    await s.run([{"type": "text", "text": "look"}, _IMAGE, _IMAGE], limits)
    assert await s.compactions() == []

    await s.run([{"type": "text", "text": "and this"}, _IMAGE], limits)

    [(index, block)] = await s.compactions()
    assert block.reason == "images"
    assert (block.images_before, block.images_after) == (3, 0)
    _, request, tools = s.llm.calls[1]
    assert tools == [] and count_images(request) <= 2
    # The message that crossed the limit is stored after the compaction row.
    stored = await s.stored()
    assert index == 2 and count_images(stored[3:]) == 1
    _, fresh, _ = s.llm.calls[2]
    assert fresh == [summary_message("SUMMARY"), stored[3]]


async def test_a_summary_without_images_is_sent_their_labels_alone(host: Host) -> None:
    s = _Setup(
        host,
        [_says("two seen", input_tokens=10), _says("SUMMARY"), _says("three")],
        context_window_tokens=1_000_000,
        max_images_per_request=2,
    )
    text_only = CompactionConfig(images=False)
    await s.run([{"type": "text", "text": "look"}, _IMAGE, _IMAGE], text_only)
    await s.run([{"type": "text", "text": "and this"}, _IMAGE], text_only)

    assert len(await s.compactions()) == 1
    _, request, _ = s.llm.calls[1]
    assert count_images(request) == 0
    content = request[0].content
    assert isinstance(content, list)
    assert [b.text for b in content if isinstance(b, TextBlock)] == [
        "look",
        "[image]",
        "[image]",
    ]
    # the model's own context keeps its images: only the summary call goes without
    stored = await s.stored()
    assert count_images(stored) == 3


def test_a_stored_image_without_images_keeps_its_id_label() -> None:
    asset = AssetBlock(storage_key="s3://bucket/a.png", mime="image/png")
    [message, _] = compaction_request(
        [Message(role="user", content=[TextBlock(text="see"), asset])], images=False
    )
    assert message.content == [
        TextBlock(text="see"),
        TextBlock(text="[image id=s3://bucket/a.png]"),
    ]


async def test_the_provider_declares_the_limits(
    host: Host,
) -> None:
    s = _Setup(host, [_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")])
    await s.run("first", CompactionConfig())
    assert len(await s.compactions()) == 1


async def test_an_undeclared_limit_is_not_checked(host: Host) -> None:
    unlimited = _Setup(
        host, [_call("a", input_tokens=9_500), _says("done")], context_window_tokens=None
    )
    await unlimited.run("first", CompactionConfig())
    assert await unlimited.compactions() == []


async def test_nothing_fires_below_both_limits(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [_call("a", input_tokens=8_000), _says("done", input_tokens=8_500)],
        max_images_per_request=3,
    )
    limits = CompactionConfig()
    await s.run([{"type": "text", "text": "look"}, _IMAGE, _IMAGE, _IMAGE], limits)
    assert len(s.llm.calls) == 2 and all(tools for _, _, tools in s.llm.calls)
    assert await s.compactions() == []


async def test_nothing_fires_without_the_setting(host: Host) -> None:
    off = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("done")],
        context_window_tokens=10_000,
        max_images_per_request=1,
    )
    await off.run([{"type": "text", "text": "look"}, _IMAGE, _IMAGE], None)
    assert len(off.llm.calls) == 2
    assert await off.compactions() == []


# === dropping the oldest images instead of summarizing ===


def _pictures(n: int) -> list[Message]:
    return [
        Message(
            role="user",
            content=[
                TextBlock(text=f"photo {i}"),
                AssetBlock(storage_key=f"k{i}", mime="image/png"),
            ],
        )
        for i in range(n)
    ]


def test_images_drop_oldest_first_in_chunks_of_half_the_limit() -> None:
    kept = {}
    for total in range(1, 13):
        request = drop_oldest_images(_pictures(total), 4)
        kept[total] = count_images(request)
        assert kept[total] <= 4
        # text is never touched: each message still opens with its own text
        assert [m.content[0] for m in request if isinstance(m.content, list)] == [
            TextBlock(text=f"photo {i}") for i in range(total)
        ]
        # the newest images are the ones kept
        assert count_images(request[total - kept[total] :]) == kept[total]
    assert kept == {1: 1, 2: 2, 3: 3, 4: 4, 5: 3, 6: 4, 7: 3, 8: 4, 9: 3, 10: 4, 11: 3, 12: 4}
    assert drop_oldest_images(_pictures(5), 4)[0].content == [
        TextBlock(text="photo 0"),
        TextBlock(text="[image id=k0] dropped from view"),
    ]


def test_the_dropped_prefix_holds_until_another_chunk_is_needed() -> None:
    history = _pictures(7)
    seven = drop_oldest_images(history, 4)
    # one more image needs no new chunk: the request before it is unchanged
    assert drop_oldest_images([*history, *_pictures(1)], 4)[:7] == seven
    # the next one does, and moves the boundary by a whole chunk
    assert count_images(drop_oldest_images([*history, *_pictures(2)], 4)) == 3
    assert drop_oldest_images(history, 4) == seven


def test_images_in_a_tool_result_count_and_drop_in_block_order() -> None:
    result = Message(
        role="tool",
        tool_call_id="tc_1",
        content=[
            TextBlock(text="a"),
            AssetBlock(storage_key="k0", mime="image/png"),
            TextBlock(text="b"),
            AssetBlock(storage_key="k1", mime="image/png"),
        ],
    )

    assert count_images([result]) == 2
    assert drop_oldest_images([result, *_pictures(1)], 2)[0].content == [
        TextBlock(text="a"),
        TextBlock(text="[image id=k0] dropped from view"),
        TextBlock(text="b"),
        AssetBlock(storage_key="k1", mime="image/png"),
    ]


def test_images_summarize_by_default() -> None:
    assert CompactionConfig().image_limit == "summarize"


@pytest.mark.parametrize(("model", "setting"), [(2, None), (600, 2), (2, 600)])
async def test_dropping_images_holds_requests_under_the_limit_without_a_summary(
    host: Host, model: int, setting: int | None
) -> None:
    s = _Setup(
        host,
        [_says("one", input_tokens=10), _says("two", input_tokens=10), _says("three")],
        context_window_tokens=1_000_000,
        max_images_per_request=model,
    )
    dropping = CompactionConfig(image_limit="drop_oldest", background=0.5, max_images=setting)
    await s.run([{"type": "text", "text": "look"}, _IMAGE, _IMAGE], dropping)
    await s.run([{"type": "text", "text": "and this"}, _IMAGE], dropping)
    await s.run([{"type": "text", "text": "and these"}, _IMAGE, _IMAGE], dropping)

    assert await s.compactions() == [] and s.events.compacted == []
    assert len(s.llm.calls) == 3 and all(tools for _, _, tools in s.llm.calls)
    assert [count_images(request) for _, request, _ in s.llm.calls] == [2, 2, 2]
    _, last, _ = s.llm.calls[2]
    texts = [
        b.text
        for m in last
        if isinstance(m.content, list)
        for b in m.content
        if isinstance(b, TextBlock)
    ]
    assert texts == [
        "look",
        "[image dropped from view]",
        "[image dropped from view]",
        "and this",
        "[image dropped from view]",
        "and these",
    ]
    # the store keeps every image
    assert count_images(await s.stored()) == 5


# === what the model sees, and what the store keeps ===


async def test_the_view_is_summary_then_the_latest_of_each_kept_tag_then_the_rest(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [
            _call("a", input_tokens=100),
            _call("b", input_tokens=200),
            _says("ok", input_tokens=9_500),
            _says("SUMMARY"),
            _says("next done"),
        ],
    )
    keep = CompactionConfig(keep=["brief", "tool:note"])
    await s.run("the brief", keep, tag="brief")
    await s.run("next", keep)

    stored = await s.stored()
    assert [m.tag for m in stored[:6]] == ["brief", None, "tool:note", None, "tool:note", None]
    [(index, block)] = await s.compactions()
    # tool:note is kept at its latest version (note b), not the first.
    assert (index, block.kept) == (6, [stored[0].id, stored[4].id])
    system, fresh, _ = s.llm.calls[4]
    assert system == _PERSONA
    assert fresh == [summary_message("SUMMARY"), stored[0], retained(stored[4]), stored[7]]
    kept_result = fresh[2]
    assert kept_result.role == "user" and isinstance(kept_result.content, list)
    assert kept_result.content[1:] == [TextBlock(text=str(stored[4].content))]


async def test_the_boundary_never_splits_a_tool_call_from_its_result(
    host: Host,
) -> None:
    s = _Setup(host, [_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")])
    await s.run("first", _WINDOW)

    stored = await s.stored()
    _, request, _ = s.llm.calls[1]
    assert not any(m.tool_calls for m in request)
    [(index, block)] = await s.compactions()
    assert (index, block.kept) == (3, [stored[1].id, stored[2].id])
    _, fresh, _ = s.llm.calls[2]
    assert fresh == [summary_message("SUMMARY"), stored[1], stored[2]]
    assert [m.role for m in fresh[1:]] == ["assistant", "tool"]


async def test_old_messages_stay_untouched_and_a_second_compaction_chains(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [
            _says("one", input_tokens=9_500),
            _says("SUMMARY 1"),
            _says("two", input_tokens=9_600),
            _says("SUMMARY 2"),
            _says("three"),
        ],
    )
    await s.run("first", _WINDOW)
    before = [Message.from_raw(m) for m in await s.stored()]
    await s.run("second", _WINDOW)
    await s.run("third", _WINDOW)

    stored = await s.stored()
    assert stored[: len(before)] == before
    assert _texts(stored) == ["first", "one", "user", "second", "two", "user", "third", "three"]
    _, request, _ = s.llm.calls[3]
    assert _texts(request) == [
        summary_message("SUMMARY 1").content,
        "second",
        "two",
        COMPACTION_PROMPT,
    ]
    _, fresh, _ = s.llm.calls[4]
    assert _texts(fresh) == [summary_message("SUMMARY 2").content, "third"]


async def test_list_for_model_reads_from_the_latest_compaction_row_plus_its_kept_rows(
    host: Host,
) -> None:
    s = _Setup(
        host,
        [
            _says("one", input_tokens=9_500),
            _says("SUMMARY 1"),
            _says("two", input_tokens=9_600),
            _says("SUMMARY 2"),
            _says("three"),
        ],
    )
    keep = CompactionConfig(keep=["brief"])
    await s.run("the brief", keep, tag="brief")
    await s.run("second", keep)
    await s.run("third", keep)

    rows = await s.stores.messages.list_for_model(_AGENT, _THREAD)
    stored = await s.stored()
    assert [m.id for m in rows] == [stored[i].id for i in (0, 5, 6, 7)]
    assert compaction_of(rows[1]) == (await s.compactions())[1][1]


async def test_a_rejected_summary_call_fails_the_run_and_drops_nothing(
    host: Host,
) -> None:
    s = _Setup(host, [_call("a", input_tokens=9_500)])  # no reply queued: the summary call raises
    assert await s.run("first", _WINDOW) is RunStatus.FAILED
    assert await s.compactions() == []
    assert [m.role for m in await s.stored()] == ["user", "assistant", "tool"]


async def test_recall_image_returns_the_stored_asset_block(stores: RuntimeStores) -> None:
    image = AssetBlock(storage_key="k/1.png", mime="image/png", asset_public_id="img_1")
    await stores.messages.append_user(_AGENT, _THREAD, [TextBlock(text="look"), image])
    ctx = CallContext(
        agent_id=_AGENT, thread_id=_THREAD, run_id="r", tool_call_id="c", turn_id="t"
    )
    tool_ = RecallImageTool(stores.messages)
    assert (await (await tool_.build({"id": "img_1"}, ctx)).execute()).content_blocks == [image]
    assert (await (await tool_.build({"id": "nope"}, ctx)).execute()).error is not None


# === the workflow ===


class _GatedLLM(FakeLLM):
    """Holds the summary call until the test releases it."""

    def __init__(self, replies: list[FakeResponse]) -> None:
        super().__init__(replies, context_window_tokens=10_000)
        self.summarizing = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: StreamListener | None = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        max_output_tokens: int | None = None,
    ) -> Message:
        if not tools:
            self.summarizing.set()
            await self.release.wait()
        return await super().complete(
            system,
            messages,
            tools,
            listener,
            allowed_tools=allowed_tools,
            max_output_tokens=max_output_tokens,
        )


async def _through_the_workflow(
    stores: RuntimeStores,
    compaction: CompactionConfig | None,
    *,
    message_during_compaction: bool = False,
) -> tuple[FakeLLM, RuntimeStores, WorkflowHistory]:
    summary = [_says("SUMMARY")] if compaction is not None else []
    llm = _GatedLLM([_call("a", input_tokens=9_500), *summary, _says("done")])
    if not message_during_compaction:
        llm.release.set()
    agent = AgentDefinition(
        id=_AGENT,
        name="Compacting",
        persona=_PERSONA,
        llm=llm,
        tools=ToolRegistry([note]),
        context_compaction=compaction,
        interleave_inbox=message_during_compaction,
    )
    activities = TemporalRuntimeActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({_AGENT: agent}))
    )
    task_queue = f"test-actant-{uuid.uuid4().hex[:8]}"
    async with await start_temporal() as env:
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[AgentThreadWorkflow],
            activities=activities.all,
        ):
            config = TemporalRuntimeConfig(task_queue=task_queue)
            runtime = AgentRuntime(client=env.client, stores=stores, config=config)
            workflow_id = await runtime.send_message(_AGENT, _THREAD, "first")
            if message_during_compaction:
                await asyncio.wait_for(llm.summarizing.wait(), timeout=20.0)
                await runtime.send_message(_AGENT, _THREAD, "meanwhile")
                await asyncio.sleep(0.5)  # let the signal land before the summary returns
                llm.release.set()
            handle = env.client.get_workflow_handle(workflow_id)
            await asyncio.wait_for(handle.result(), timeout=20.0)
            history = await handle.fetch_history()
    return llm, stores, history


async def test_the_workflow_compacts_then_runs_the_same_turn_and_replays(
    stores: RuntimeStores,
) -> None:
    llm, stores, history = await _through_the_workflow(stores, _WINDOW)
    assert len(llm.calls) == 3 and llm.calls[1][2] == []
    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.kind for m in stored].count("compaction") == 1
    assert [run.turn_count for run in await stores.runs.list_for_thread(_AGENT, _THREAD)] == [2]
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)


async def test_a_message_arriving_during_compaction_lands_after_the_compaction_row(
    stores: RuntimeStores,
) -> None:
    llm, stores, history = await _through_the_workflow(
        stores, _WINDOW, message_during_compaction=True
    )
    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.kind for m in stored] == ["message"] * 3 + ["compaction"] + ["message"] * 2
    assert _texts([stored[0], *stored[4:]]) == ["first", "meanwhile", "done"]
    _, fresh, _ = llm.calls[2]
    assert _texts(fresh) == [
        summary_message("SUMMARY").content,
        "",
        "tool",
        "meanwhile",
    ]
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)


async def test_the_workflow_without_compaction_replays(stores: RuntimeStores) -> None:
    llm, stores, history = await _through_the_workflow(stores, None)
    assert len(llm.calls) == 2
    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert all(m.kind == "message" for m in stored)
    await Replayer(workflows=[AgentThreadWorkflow]).replay_workflow(history)


# === written ahead, in the background ===

_AHEAD = CompactionConfig(background=0.5)


class _AheadLLM(FakeLLM):
    """Turns answer from the queue; a summary call (no tools) answers ``SUMMARY``
    after ``summary_s``, beside the turns."""

    def __init__(self, replies: list[FakeResponse], *, summary_s: float = 0.0) -> None:
        super().__init__(replies, context_window_tokens=10_000)
        self.summary_s = summary_s
        self.summaries: list[list[Message]] = []
        self.turns: list[list[Message]] = []
        self.release = asyncio.Event()
        self.release.set()
        # Hold summaries until this many turns have started, then let one finish.
        self.release_at: int | None = None
        self.fail = False

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: StreamListener | None = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        max_output_tokens: int | None = None,
    ) -> Message:
        if not tools:
            self.summaries.append(list(messages))
            await self.release.wait()
            await asyncio.sleep(self.summary_s)
            if self.fail:
                raise RuntimeError("summarizer down")
            return Message(role="assistant", content="SUMMARY")
        self.turns.append(list(messages))
        if len(self.turns) == self.release_at:
            self.release.set()
            await asyncio.sleep(0.05)
        return await super().complete(
            system,
            messages,
            tools,
            listener,
            allowed_tools=allowed_tools,
            max_output_tokens=max_output_tokens,
        )


def _ahead(host: Host, replies: list[FakeResponse], *, summary_s: float = 0.0) -> _Setup:
    return _Setup(host, [], llm=_AheadLLM(replies, summary_s=summary_s))


def test_background_sits_below_the_threshold() -> None:
    for bad in (0.0, 0.9, 0.95):
        try:
            CompactionConfig(background=bad)
        except ValueError:
            continue
        raise AssertionError(f"background={bad} was accepted")


async def test_a_summary_written_ahead_never_holds_a_turn_and_lands_at_a_boundary(
    host: Host,
) -> None:
    s = _ahead(
        host,
        [
            _call("a", input_tokens=6_000),  # past 50%: the next turn starts a summary
            _call("b", input_tokens=6_100),
            _call("c", input_tokens=6_200),
            _says("done", input_tokens=500),
        ],
    )
    llm = s.llm
    assert isinstance(llm, _AheadLLM)
    llm.release.clear()
    llm.release_at = 3
    assert await s.run("first", _AHEAD) is RunStatus.IDLE

    # One summary, of what preceded the turn open when it started.
    [request] = llm.summaries
    assert _texts(request) == ["first", COMPACTION_PROMPT]
    # Turns 2 and 3 ran on the full context while it was written.
    assert all(_texts(turn)[0] == "first" for turn in llm.turns[:3])
    stored = await s.stored()
    [(index, block)] = await s.compactions()
    # Stored at the first boundary after it was ready; everything after "first" kept.
    assert index == 7 and block.kept == [m.id for m in stored[1:7]]
    assert llm.turns[3] == [summary_message("SUMMARY"), *stored[1:7]]
    assert block.tokens_before > 5_000


async def test_the_hard_limit_waits_for_the_summary_in_flight_instead_of_a_second(
    host: Host,
) -> None:
    s = _ahead(
        host,
        [
            _call("a", input_tokens=6_000),
            _call("b", input_tokens=9_500),  # the next request crosses 90%
            _says("done", input_tokens=500),
        ],
        summary_s=0.2,
    )
    llm = s.llm
    assert isinstance(llm, _AheadLLM)
    assert await s.run("first", _AHEAD) is RunStatus.IDLE

    assert len(llm.summaries) == 1 and len(await s.compactions()) == 1
    stored = await s.stored()
    _, block = (await s.compactions())[0]
    assert block.kept == [m.id for m in stored[1:5]]
    assert llm.turns[2][0] == summary_message("SUMMARY")


async def test_a_run_ends_without_waiting_and_the_summary_stores_itself(host: Host) -> None:
    s = _ahead(host, [_call("a", input_tokens=6_000), _says("done", input_tokens=6_100)])
    assert isinstance(s.llm, _AheadLLM)
    s.llm.release.clear()
    assert await s.run("first", _AHEAD) is RunStatus.IDLE
    assert await s.compactions() == []

    s.llm.release.set()
    assert "compaction" in await _summary_rows(s.stores)
    stored = await s.stored()
    [(index, block)] = await s.compactions()
    assert index == 4 and block.kept == [m.id for m in stored[1:4]]


async def _summary_rows(stores: RuntimeStores) -> list[str]:
    """The thread's message kinds once its summary is stored (or after 5 s)."""
    kinds: list[str] = []
    for _ in range(100):
        kinds = [m.kind for m in await stores.messages.list_for_thread(_AGENT, _THREAD)]
        if "compaction" in kinds:
            break
        await asyncio.sleep(0.05)
    return kinds


async def test_a_run_never_waits_on_a_summary_and_the_summary_lands_on_its_own(
    stores: RuntimeStores,
) -> None:
    # One turn per run, its caller waiting for the thread to close before the next:
    # the summary started ahead outlives the run, which closes at once.
    llm = _AheadLLM(
        [_call("a", input_tokens=6_000), _call("b", input_tokens=6_100), _says("done")],
        summary_s=2.0,
    )
    agent = AgentDefinition(
        id=_AGENT,
        name="Compacting",
        persona=_PERSONA,
        llm=llm,
        tools=ToolRegistry([note]),
        max_turns_per_thread=1,
        context_compaction=_AHEAD,
    )
    activities = TemporalRuntimeActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({_AGENT: agent}))
    )
    task_queue = f"test-actant-{uuid.uuid4().hex[:8]}"
    workflows = [AgentThreadWorkflow, ContextSummaryWorkflow]
    histories = []
    async with await start_temporal() as env:
        async with Worker(
            env.client, task_queue=task_queue, workflows=workflows, activities=activities.all
        ):
            config = TemporalRuntimeConfig(task_queue=task_queue)
            runtime = AgentRuntime(client=env.client, stores=stores, config=config)
            for text in ("first", "second"):
                started = asyncio.get_running_loop().time()
                workflow_id = await runtime.send_message(_AGENT, _THREAD, text)
                handle = env.client.get_workflow_handle(workflow_id)
                await asyncio.wait_for(handle.result(), timeout=20.0)
                assert asyncio.get_running_loop().time() - started < 1.5
                histories.append(await handle.fetch_history())
            # the second run found the first's summary in flight and started none
            assert len(llm.summaries) == 1
            kinds = await _summary_rows(stores)
            summary = env.client.get_workflow_handle(f"{workflow_id}-summary")
            await asyncio.wait_for(summary.result(), timeout=20.0)
            histories.append(await summary.fetch_history())

    # the thread had closed: the summary's workflow stored it
    assert kinds == ["message"] * 6 + ["compaction"]
    scheduled = [
        e.activity_task_scheduled_event_attributes.activity_type.name
        for e in histories[-1].events
        if e.HasField("activity_task_scheduled_event_attributes")
    ]
    assert scheduled == ["summarize_context", "store_summary"]
    for history in histories:
        await Replayer(workflows=workflows).replay_workflow(history)


async def test_a_summary_ready_mid_run_lands_at_the_next_turn(stores: RuntimeStores) -> None:
    llm = _AheadLLM(
        [
            _call("a", input_tokens=6_000),  # past 50%: the next turn starts a summary
            _call("b", input_tokens=6_100),
            _call("c", input_tokens=6_200),
            _says("done", input_tokens=500),
        ]
    )
    llm.release.clear()
    llm.release_at = 3
    agent = AgentDefinition(
        id=_AGENT,
        name="Compacting",
        persona=_PERSONA,
        llm=llm,
        tools=ToolRegistry([note]),
        context_compaction=_AHEAD,
    )
    activities = TemporalRuntimeActivities(
        ActivityContext(stores=stores, resolve_agent=static_agents({_AGENT: agent}))
    )
    task_queue = f"test-actant-{uuid.uuid4().hex[:8]}"
    workflows = [AgentThreadWorkflow, ContextSummaryWorkflow]
    async with await start_temporal() as env:
        async with Worker(
            env.client, task_queue=task_queue, workflows=workflows, activities=activities.all
        ):
            config = TemporalRuntimeConfig(task_queue=task_queue)
            runtime = AgentRuntime(client=env.client, stores=stores, config=config)
            workflow_id = await runtime.send_message(_AGENT, _THREAD, "first")
            handle = env.client.get_workflow_handle(workflow_id)
            await asyncio.wait_for(handle.result(), timeout=20.0)
            history = await handle.fetch_history()

    [request] = llm.summaries
    assert _texts(request) == ["first", COMPACTION_PROMPT]
    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    [index] = [i for i, m in enumerate(stored) if m.kind == "compaction"]
    # sent to the thread, which stored it at a boundary: the last turn saw it
    assert index < len(stored) - 1
    assert llm.turns[-1][0] == summary_message("SUMMARY")
    await Replayer(workflows=workflows).replay_workflow(history)


async def test_a_failed_background_summary_changes_nothing(host: Host) -> None:
    s = _ahead(host, [_call("a", input_tokens=6_000), _says("done", input_tokens=6_100)])
    assert isinstance(s.llm, _AheadLLM)
    s.llm.fail = True
    assert await s.run("first", _AHEAD) is RunStatus.IDLE

    summary = host.client.get_workflow_handle(f"{s.queue}-{_THREAD}-summary")
    with pytest.raises(WorkflowFailureError):
        await asyncio.wait_for(summary.result(), 10)
    assert len(s.llm.summaries) == 1 and await s.compactions() == []


# === on an app's own prompt ===


async def test_an_apps_prompt_replaces_the_generic_one(host: Host) -> None:
    s = _Setup(host, [_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")])
    await s.run("first", CompactionConfig(prompt="Keep the plan."))

    _, request, _ = s.llm.calls[1]
    assert _texts(request) == ["first", "Keep the plan."]


async def test_an_apps_prompt_is_kept_when_the_capped_summary_is_written_again(
    host: Host,
) -> None:
    fast = FakeLLM([FakeResponse(text="half a summ", output_tokens=1_000)])
    s = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("WHOLE SUMMARY"), _says("done")],
        summarizers={"fast": fast},
    )
    config = CompactionConfig(summarizer="fast", summary_tokens=1_000, prompt="Keep the plan.")
    await s.run("first", config)

    [(_, capped, _)] = fast.calls
    assert str(capped[-1].content).startswith("Keep the plan.\n\nFit the summary")
    _, whole, _ = s.llm.calls[1]
    assert _texts(whole) == ["first", "Keep the plan."]


def test_an_empty_prompt_is_refused() -> None:
    with pytest.raises(ValueError, match="prompt"):
        CompactionConfig(prompt="  ")


# === on a summarizer of its own ===


async def test_a_named_summarizer_writes_the_summary_capped_and_told_its_length(
    host: Host,
) -> None:
    fast = FakeLLM([_says("FAST SUMMARY", input_tokens=9_000)], context_window_tokens=400_000)
    s = _Setup(host, [_call("a", input_tokens=9_500), _says("done")], summarizers={"fast": fast})
    config = CompactionConfig(summarizer="fast", summary_tokens=2_000)
    assert await s.run("first", config) is RunStatus.IDLE

    [(_, block)] = await s.compactions()
    assert block.summary == "FAST SUMMARY"
    assert len(s.llm.calls) == 2  # the two turns; the summary was not the agent's
    [(system, request, tools)] = fast.calls
    assert (system, tools) == (_PERSONA, [])
    assert fast.max_output_tokens == [2_000]
    assert "about 1000 words" in str(request[-1].content)


async def test_a_request_the_summarizer_cannot_take_is_summarized_on_the_agents_model(
    host: Host,
) -> None:
    small = FakeLLM([], context_window_tokens=1_000)  # under the 2,000-token cap alone
    s = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")],
        summarizers={"small": small},
    )
    await s.run("first", CompactionConfig(summarizer="small", summary_tokens=2_000))

    assert small.calls == []
    [(_, block)] = await s.compactions()
    assert block.summary == "SUMMARY"


async def test_a_summary_cut_short_at_the_cap_is_written_again_whole(
    host: Host,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fast = FakeLLM([FakeResponse(text="half a summ", output_tokens=1_000)])
    s = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("WHOLE SUMMARY"), _says("done")],
        summarizers={"fast": fast},
    )
    with caplog.at_level(logging.WARNING):
        await s.run("first", CompactionConfig(summarizer="fast", summary_tokens=1_000))

    [(_, block)] = await s.compactions()
    assert block.summary == "WHOLE SUMMARY"
    assert s.llm.max_output_tokens[1] is not None and s.llm.max_output_tokens[1] > 1_000
    assert any("summary_retried" in r.getMessage() for r in caplog.records)


async def _in_a_workflow(
    stores: RuntimeStores,
    llm: FakeLLM,
    compaction: CompactionConfig,
    summarizers: dict[str, FakeLLM] | None = None,
) -> tuple[RuntimeStores, BaseException | None]:
    """One message through the workflow; the stores, and what the thread failed with."""

    agent = AgentDefinition(
        id=_AGENT,
        name="Compacting",
        persona=_PERSONA,
        llm=llm,
        tools=ToolRegistry([note]),
        context_compaction=compaction,
    )
    context = ActivityContext(
        stores=stores, resolve_agent=static_agents({_AGENT: agent}), summarizers=summarizers
    )
    task_queue = f"test-actant-{uuid.uuid4().hex[:8]}"
    async with await start_temporal() as env:
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=[AgentThreadWorkflow],
            activities=TemporalRuntimeActivities(context).all,
        ):
            config = TemporalRuntimeConfig(task_queue=task_queue)
            runtime = AgentRuntime(client=env.client, stores=stores, config=config)
            workflow_id = await runtime.send_message(_AGENT, _THREAD, "first")
            try:
                await asyncio.wait_for(
                    env.client.get_workflow_handle(workflow_id).result(), timeout=30.0
                )
            except WorkflowFailureError as error:
                return stores, error.cause
    return stores, None


async def test_an_unregistered_summarizer_fails_the_run_and_says_so(stores: RuntimeStores) -> None:
    llm = FakeLLM([_call("a", input_tokens=9_500)], context_window_tokens=10_000)
    stores, failed = await _in_a_workflow(stores, llm, CompactionConfig(summarizer="nope"))
    [run] = await stores.runs.list_for_thread(_AGENT, _THREAD)
    assert failed is None and llm.calls == [] and run.status is RunStatus.FAILED
    assert "no summarizer named 'nope'" in (run.stop_reason or "")


class _FlakySummaryLLM(FakeLLM):
    """Its first summary call (a call without tools) fails, as a provider outage does."""

    def __init__(self, replies: list[FakeResponse]) -> None:
        super().__init__(replies, context_window_tokens=10_000)
        self.failed = False

    async def complete(
        self,
        system: str,
        messages: Sequence[Message],
        tools: list[dict],
        listener: StreamListener | None = None,
        *,
        allowed_tools: tuple[str, ...] = (),
        max_output_tokens: int | None = None,
    ) -> Message:
        if not tools and not self.failed:
            self.failed = True
            raise RuntimeError("provider unavailable")
        return await super().complete(
            system,
            messages,
            tools,
            listener,
            allowed_tools=allowed_tools,
            max_output_tokens=max_output_tokens,
        )


async def test_a_failed_summary_call_backs_off_and_compacts_within_the_same_run(
    stores: RuntimeStores,
) -> None:
    llm = _FlakySummaryLLM([_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")])
    stores, failed = await _in_a_workflow(stores, llm, _WINDOW)
    assert failed is None and llm.failed
    [run] = await stores.runs.list_for_thread(_AGENT, _THREAD)
    assert run.status is RunStatus.IDLE and run.turn_count == 2
    stored = await stores.messages.list_for_thread(_AGENT, _THREAD)
    assert [m.kind for m in stored].count("compaction") == 1


async def test_a_summarizer_that_fails_falls_back_to_the_agents_model(
    host: Host,
) -> None:
    down = FakeLLM([])  # no reply queued: the call raises, as a refused capped answer does
    s = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("SUMMARY"), _says("done")],
        summarizers={"down": down},
    )
    assert await s.run("first", CompactionConfig(summarizer="down")) is RunStatus.IDLE
    [(_, block)] = await s.compactions()
    assert block.summary == "SUMMARY" and len(down.calls) == 1


class _RefusedSummaryLLM(FakeLLM):
    """Refuses every summary call (a call without tools)."""

    async def complete(self, system, messages, tools, listener=None, **options) -> Message:
        answer = await super().complete(system, messages, tools, listener, **options)
        if not tools:
            raise StreamInterrupted("refusal", retryable=False)
        return answer


async def test_a_refused_summary_fails_the_run_without_asking_again(
    stores: RuntimeStores,
) -> None:
    replies = [_call("a", input_tokens=9_500), *[_says("no")] * 3]
    llm = _RefusedSummaryLLM(replies, context_window_tokens=10_000)
    await _in_a_workflow(stores, llm, _WINDOW)
    [run] = await stores.runs.list_for_thread(_AGENT, _THREAD)
    assert run.status is RunStatus.FAILED and "refusal" in (run.stop_reason or "")
    assert len(llm.calls) == 2  # the turn, and one summary call


async def test_a_summarizer_cut_at_its_cap_falls_back_to_the_agents_model(host: Host) -> None:
    """As every provider does: an answer out of length raises, and is not returned."""
    fast = _RefusedSummaryLLM([_says("half a summ")])
    s = _Setup(
        host,
        [_call("a", input_tokens=9_500), _says("WHOLE"), _says("done")],
        summarizers={"fast": fast},
    )
    await s.run("first", CompactionConfig(summarizer="fast", summary_tokens=1_000))
    [(_, block)] = await s.compactions()
    assert block.summary == "WHOLE" and len(fast.calls) == 1


async def test_a_cancel_leaves_the_summary_in_flight_and_the_thread_goes_on(host: Host) -> None:
    replies = [_call("a", input_tokens=6_000), _call("b", input_tokens=9_500), _says("next done")]
    llm = _AheadLLM(replies)
    llm.release.clear()
    agent = AgentDefinition(
        id=_AGENT,
        name="a",
        persona="p",
        llm=llm,
        tools=ToolRegistry([note]),
        context_compaction=_AHEAD,
    )
    runtime = AgentRuntime(
        client=host.client,
        stores=host.stores,
        resolve_agent=static_agents({_AGENT: agent}),
        config=TemporalRuntimeConfig(task_queue=uuid.uuid4().hex),
    )

    async def runs() -> list[RunStatus]:
        found = await host.stores.runs.list_for_thread(_AGENT, _THREAD)
        return [run.status for run in found]

    async def until(ready: Callable[[], Awaitable[bool]]) -> None:
        async with asyncio.timeout(20):
            while not await ready():
                await asyncio.sleep(0.05)

    async def held() -> bool:  # past the hard limit, waiting on the summary
        calls = await host.stores.tool_calls.get_open_for_thread(_AGENT, _THREAD)
        return len(llm.turns) == 2 and len(llm.summaries) == 1 and not calls

    async def answered() -> bool:
        return await runs() == [RunStatus.IDLE, RunStatus.CANCELLED]

    worker = asyncio.create_task(runtime.run_worker())
    try:
        await runtime.send_message(_AGENT, _THREAD, "first")
        await until(held)
        await asyncio.sleep(0.5)
        await runtime.cancel_thread(_AGENT, _THREAD)
        await runtime.send_message(_AGENT, _THREAD, "next")
        await asyncio.sleep(0.2)
        llm.release.set()
        await until(answered)
        assert len(llm.summaries) == 1  # the one that was in flight, not a second
    finally:
        await runtime.shutdown()
        await worker


async def test_a_compaction_made_again_after_a_lost_worker_changes_nothing(
    stores: RuntimeStores,
) -> None:
    llm = _AheadLLM([])
    agent = AgentDefinition(id=_AGENT, name="a", persona="p", llm=llm, tools=ToolRegistry([note]))
    context = ActivityContext(stores=stores, resolve_agent=static_agents({_AGENT: agent}))
    await stores.messages.append_user(_AGENT, _THREAD, "first")
    await stores.runs.create(_AGENT, _THREAD, run_id="r", max_turns=5)
    payload = CompactContextInput(
        _AGENT, _THREAD, "r", "n", 1, CompactionTrigger("tokens", 9_500, 0), CompactionConfig()
    )
    for _ in range(2):
        await CompactionActivities(context).compact_context(payload)
    kinds = [m.kind for m in await stores.messages.list_for_thread(_AGENT, _THREAD)]
    assert kinds.count("compaction") == 1 and len(llm.summaries) == 1
