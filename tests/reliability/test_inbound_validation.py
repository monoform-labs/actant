"""Only storable payloads may get a durable operation and a place in the queue."""

from unittest.mock import Mock
from typing import Any

import pytest

from actant.infra.blocks import AssetBlock, TextBlock, UrlImageBlock
from actant.runtime import AgentRuntime, admission
from actant.runtime.temporal.types import InboundMessage, ThreadInput


@pytest.mark.parametrize("invalid", ["url", "asset", "key", "tag", "content"])
async def test_rejected_input_safe_to_correct_with_the_same_operation(stores, invalid):
    runtime = AgentRuntime(client=Mock(), stores=stores)
    content: Any = "text"
    key: Any = "one"
    tag: Any = None
    if invalid == "url":
        content = [UrlImageBlock(url="temporary", media_type="image/png")]
    elif invalid == "asset":
        content = [{"type": "asset", "mime": "image/png"}]
    elif invalid == "key":
        key = 12
    elif invalid == "tag":
        tag = 12
    else:
        content = 12
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(ValueError):
            await runtime.admit_message(tx, content, key=key, tag=tag)
        assert not await tx.receipts.ordered("inbox")
        assert not await tx.receipts.get("sequence", "inbox")
        valid = [TextBlock(text="caption"), AssetBlock(storage_key="key", mime="image/png")]
        first = await runtime.admit_message(tx, valid, key="one")
        assert first.position == 1
        assert await runtime.admit_message(tx, valid, key="one") == first
        saved = await admission.accepted_message(tx, "one")
        assert saved and saved[1].content == [b.model_dump(mode="json") for b in valid]


async def test_raw_envelopes_follow_the_same_persistence_rules(stores):
    async with stores.thread_transaction("a", "t") as tx:
        with pytest.raises(ValueError):
            await admission.accept(
                tx,
                ThreadInput("a", "t"),
                InboundMessage([{"type": "image_url", "url": "temporary"}]),
                workflow_id="w",
                scope="q",
            )
        assert not await tx.receipts.ordered("inbox")
