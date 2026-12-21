"""Prepare a summary from ordered headers. Only retained rows need their bodies."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from actant.infra.json_values import fingerprint
from actant.llm.messages import Message
from actant.runtime.interfaces.stores import MessageStore


def revision(base: str | None, ids: Sequence[str | None]) -> str:
    return fingerprint([base, ids])


@dataclass(frozen=True)
class Selection:
    base: str | None
    source_revision: str | None
    visible: list[str]
    history: list[str]
    kept: list[str]


def select_rows(
    headers: Iterable[tuple[str, str, str | None, bool]],
    through: str,
    tags: Sequence[str],
) -> Selection | None:
    """Keep the latest tagged rows through the boundary and the visible suffix, in order."""
    wanted = set(tags)
    tagged: dict[str, tuple[int, str]] = {}
    visible: list[str] = []
    history: list[str] = []
    prefix: list[str | None] = []
    suffix: list[str] = []
    base = None
    reached = False
    for position, (key, kind, tag, shown) in enumerate(headers):
        if shown:
            visible.append(key)
            if kind == "compaction":
                base = key
            elif not reached:
                prefix.append(key)
            else:
                suffix.append(key)
        if kind == "message" and wanted:
            history.append(key)
            if not reached and tag is not None and tag in wanted:
                tagged[tag] = (position, key)
        if key == through:
            reached = True
    if not reached:
        return None
    # build_view represents the latest summary with one synthetic message at the front,
    # even when the boundary itself refers to a row retained by that summary.
    if base is not None:
        prefix.insert(0, None)
    source = revision(base, prefix) if prefix and prefix[-1] == through else None
    return Selection(
        base, source, visible, history, [key for _, key in sorted(tagged.values())] + suffix
    )


@dataclass(frozen=True)
class SummaryInput:
    selection: Selection
    messages: list[Message]


@runtime_checkable
class _Reader(Protocol):
    async def summary_input(
        self, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
    ) -> SummaryInput | None: ...


def from_messages(
    history: Sequence[Message], rows: Sequence[Message], through: str, tags: Sequence[str]
) -> SummaryInput | None:
    shown = {m.id for m in rows}
    result = select_rows(
        ((m.id, m.kind, m.tag, m.id in shown) for m in history if m.id is not None), through, tags
    )
    if result is None or result.visible != [m.id for m in rows]:
        return None
    kept = set(result.kept)
    return SummaryInput(result, [m for m in history if m.id in kept])


async def load(
    store: MessageStore, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
) -> SummaryInput | None:
    if isinstance(store, _Reader):
        return await store.summary_input(agent_id, thread_id, through, tags)
    rows = await store.list_for_model(agent_id, thread_id)
    history = await store.list_for_thread(agent_id, thread_id)
    return from_messages(history, rows, through, tags)
