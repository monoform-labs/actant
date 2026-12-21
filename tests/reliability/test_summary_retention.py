"""Losing even one source row invalidates the replacement. New suffixes remain valid."""

import pytest
from sqlalchemy import delete
from test_background_job import ahead, model_for_summary
from test_compaction_authority import measured

from actant.llm.providers.fake import FakeLLM, FakeResponse
from actant.runtime.stores.postgres import ActantMessageModel, SQLAlchemyRuntimeStores
from actant.runtime.temporal.types import FinalizeRunInput, StoreSummaryInput


async def prune_first(stores):
    if isinstance(stores, SQLAlchemyRuntimeStores):
        first = (await stores.messages.list_for_thread("a", "t"))[0]
        async with stores.messages.session_factory.begin() as session:
            await session.execute(
                delete(ActantMessageModel).where(ActantMessageModel.message_id == first.id)
            )
    else:
        del stores.messages._messages["a", "t"][0]


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("change", ["prefix", "tail"])
async def test_prepared_summary_requires_the_same_visible_prefix(stores, background, change):
    async def alter():
        if change == "prefix":
            await prune_first(stores)
        else:
            await stores.messages.append_user("a", "t", "report", tag="report")

    if background:
        _, runs, job = await ahead(stores, model_for_summary())
        issued = await runs.summarize_context(job)
        await runs.finalize_run(FinalizeRunInput("a", "t", "r", "completed", 1))
        await alter()
        await runs.store_summary(StoreSummaryInput("a", "t", "r", issued, job.config))
    else:

        class Model(FakeLLM):
            async def complete(self, *args, **kwargs):
                result = await super().complete(*args, **kwargs)
                await alter()
                return result

        model = Model([FakeResponse(text="summary")], context_window_tokens=10_000)
        _, runs, job = await measured(stores, model)
        result = await runs.compact_context(job)
        assert bool(result) == (change == "tail")
        assert len(model.calls) == 1
    rows = await stores.messages.list_for_model("a", "t")
    assert sum(m.kind == "compaction" for m in rows) == int(change == "tail")
    assert sum(m.tag == "report" for m in rows) == int(change == "tail")


async def test_a_hidden_kept_asset_removed_during_preparation_is_not_referenced(stores):
    from test_transcript_order import summary
    from actant.infra.blocks import AssetBlock
    from actant.runtime.compaction import compaction_of
    from actant.runtime.temporal.types import CompactionConfig

    archived = await stores.messages.append_user(
        "a", "t", [AssetBlock(storage_key="old", mime="text/plain")], tag="archive"
    )
    await stores.messages.append_compaction("a", "t", summary("older", []))
    model = FakeLLM([FakeResponse(text="summary")], context_window_tokens=10_000)
    ctx, runs, job = await measured(stores, model, CompactionConfig(keep=["archive"]))
    passes = []

    async def prepare(messages):
        passes.append(True)
        if len(passes) == 2:
            await prune_first(stores)
        return messages

    ctx.message_preprocessor = prepare
    assert await runs.compact_context(job)
    assert len(model.calls) == 1
    rows = await stores.messages.list_for_model("a", "t")
    block = compaction_of(rows[-1])
    assert block and archived.id not in block.kept
