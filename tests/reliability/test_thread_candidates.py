"""A staged writer sees committed candidates plus its own staged thread."""

from dataclasses import replace

import pytest


async def test_bound_queries_include_committed_threads_but_cannot_modify_them(stores):
    shared = await stores.threads.get_or_create("other", "t")
    await stores.threads.update(replace(shared, parent_thread_id="p"))
    await stores.threads.get_or_create("a", "sibling")
    async with stores.thread_transaction("a", "t") as tx:
        here = await tx.threads.get("a", "t")
        await tx.threads.update(replace(here, parent_thread_id="p"))
        assert {t.agent_id for t in await tx.threads.list_named("t")} == {"a", "other"}
        assert {t.agent_id for t in await tx.threads.list_children("p")} == {"a", "other"}
        assert {t.id for t in await tx.threads.list_for_agent("a")} == {"t", "sibling"}
    with pytest.raises(ValueError):
        async with stores.thread_transaction("a", "t") as tx:
            await tx.threads.update(replace(shared, parent_thread_id="wrong"))
    assert (await stores.threads.get("other", "t")).parent_thread_id == "p"
