"""A header-only summary selection must pick the same ordered rows as the full transcript."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event, update
from test_compaction_authority import measured
from test_transcript_order import summary

from actant.infra.blocks import AssetBlock
from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime import summary_input
from actant.runtime.compaction import build_view, kept_ids
from actant.runtime.stores.postgres import ActantMessageModel, SQLAlchemyRuntimeStores
from actant.runtime.stores.postgres.models import ActantMessagePartModel
from actant.runtime.temporal.activities import summary_jobs


@pytest.mark.parametrize("compact", [False, True])
async def test_select_retained_rows_and_revision_at_every_boundary(stores, compact):
    store = stores.messages
    await store.append_user("other", "t", "foreign", tag="same")
    await store.append_user("a", "t", "superseded", tag="same")
    await store.append_user(
        "a", "t", [AssetBlock(storage_key="note", mime="text/plain")], tag="hidden"
    )
    a = await store.append_user("a", "t", "retained", tag="same")
    if compact:
        await store.append_compaction("a", "t", summary("previous", [a.id]))
    b = await store.append_user("a", "t", "newer", tag="new")
    if compact:
        marker = await store.append_compaction("a", "t", summary("latest", [b.id, a.id]))
        if isinstance(stores, SQLAlchemyRuntimeStores):
            # Restored histories may have an unpositioned prefix including the last marker.
            rows = await store.list_for_thread("a", "t")
            assert rows[-1].id == marker.id
            async with store.session_factory.begin() as session:
                m = ActantMessageModel
                for i, msg in enumerate(rows):
                    await session.execute(
                        update(m)
                        .where(m.message_id == msg.id)
                        .values(
                            position=None,
                            created_at=datetime(2021, 1, 1, tzinfo=UTC) + timedelta(seconds=i),
                        )
                    )
    await store.append_user("a", "t", "late", tag="same")
    await store.append_user("a", "t", "later")
    visible = await store.list_for_model("a", "t")
    ids = [m.id for m in visible]
    model = build_view(visible)
    history = await store.list_for_thread("a", "t")
    assert not await summary_input.load(store, "a", "t", "gone", [])
    for tags in ([], ["hidden", "same", "new", "same"]):
        for i, row in enumerate(history):
            assert row.id
            value = await summary_input.load(store, "a", "t", row.id, tags)
            assert value
            selected = value.selection
            assert selected.base == model.compaction_id and selected.visible == ids
            assert selected.source_revision == (
                summary_jobs.source_revision(model, model.ids.index(row.id) + 1)
                if row.id in model.ids
                else None
            )
            keep = set(kept_ids(history, i + 1, tags))
            expected = [
                m
                for j, m in enumerate(history)
                if m.id in keep or j > i and m.id in ids and m.kind == "message"
            ]
            assert value.messages == expected
            assert selected.kept == [m.id for m in expected]
            if tags:
                assert selected.history == [m.id for m in history if m.kind == "message"]


async def test_stale_preparation_cannot_hide_a_direct_append(stores):
    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10000)
    ctx, runs, job = await measured(stores, model)
    candidate = await runs.summaries.generate(job, foreground=True)

    async def append(messages):
        await stores.messages.append_user("a", "t", "arrived during asset resolution")
        return messages

    ctx.message_preprocessor = append
    assert await runs.summaries.publish(job, candidate) is None
    ctx.message_preprocessor = None
    assert not any(m.kind == "compaction" for m in await stores.messages.list_for_thread("a", "t"))
    assert await runs.summaries.publish(job, candidate)
    assert len(model.calls) == 1
    assert (await stores.messages.list_for_model("a", "t"))[
        0
    ].content == "arrived during asset resolution"


async def test_selection_does_not_load_discarded_asset_bodies(stores):
    if not isinstance(stores, SQLAlchemyRuntimeStores):
        return
    messages = stores.messages
    asset = await messages.append_user("a", "t", "kept", tag="asset")
    marker = await messages.append_compaction("a", "t", summary("old", []))
    for _ in range(8):
        await messages.append_user("a", "t", [AssetBlock(storage_key="omitted", mime="image/png")])
    boundary = await messages.append_user("a", "t", "covered")
    suffix = await messages.append_user("a", "t", "new")
    loaded = []

    def record(part, context):
        loaded.append(part.message_id)

    event.listen(ActantMessagePartModel, "load", record)
    try:
        source = await summary_input.load(messages, "a", "t", boundary.id, ["asset"])
    finally:
        event.remove(ActantMessagePartModel, "load", record)
    assert source and source.selection.kept == [asset.id, suffix.id]
    assert sorted(loaded) == sorted([asset.id, marker.id, suffix.id])
