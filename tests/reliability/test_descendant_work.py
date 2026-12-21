"""An observed path must be present and locked in full before a withdrawal."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from runtime_fixtures import postgres_stores
from sql_work import measure
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from test_descendant_proof import delegate
from worker_fixtures import context

from actant.runtime import AgentRuntime, admission
from actant.runtime.cancellation import record_cancelled
from actant.runtime.stores.postgres.models import ActantThreadModel
from actant.runtime.temporal.activities.runs import RunActivities
from actant.runtime.temporal.types import (
    ApplyThreadCancellationInput,
    FinalizeRunInput,
    StartRunInput,
)


async def test_path_locks_are_complete_and_never_recreate_missing_threads():
    async with postgres_stores("locks_" + uuid4().hex) as stores:
        keys = [("z", "shared"), ("A", "shared"), ("a", "west"), ("a", "east"), ("é", "north")]
        async with stores.thread_transactions(keys):
            pass
        absent = ("a", "gone")
        async with stores.path_transactions([absent, *keys]) as locked:
            assert not locked
        with pytest.raises(KeyError):
            await stores.threads.get(*absent)
        with measure(stores) as work:
            async with stores.path_transactions([*keys, keys[0]]) as locked:
                assert list(locked) == sorted(keys)
                assert work.statements == 1
                for a, t in keys:
                    async with stores.threads.session_factory() as competitor:
                        m = ActantThreadModel
                        with pytest.raises(DBAPIError) as denied:
                            await competitor.execute(
                                select(m)
                                .where(m.agent_id == a, m.thread_id == t)
                                .with_for_update(nowait=True)
                            )
                        assert getattr(denied.value.orig, "sqlstate", None) == "55P03"


@pytest.mark.parametrize(("deep", "budget"), [(True, 1600), (False, 871)])
async def test_cancel_closed_descendants_and_queued_leaf(deep, budget):
    async with postgres_stores("stop_" + uuid4().hex) as stores:
        runtime = AgentRuntime(client=Mock(), stores=stores)
        runs = RunActivities(context(stores))
        root = ("a", "root")
        await runs.start_run(StartRunInput(*root, "root", 3))
        nodes = [("a", f"n{i}") for i in range(32)]
        parent = root
        for node in nodes:
            opening = await delegate(runtime, parent, node, "open")
            await runs.start_run(StartRunInput(*node, node[1], 3, opening=[opening]))
            if deep:
                parent = node
        leaf = ("a", "queued")
        await delegate(runtime, parent, leaf, "leaf")
        for node in nodes:
            await runs.finalize_run(FinalizeRunInput(*node, node[1], "failed", 0))
        await record_cancelled(stores, *root, expected_run_id="root")
        target = ApplyThreadCancellationInput(*root, "root")
        with measure(stores) as work:
            assert await runtime._cancel_descendants(target)
        assert 0 < work.statements <= budget
        async with stores.thread_transaction(*leaf) as tx:
            saved = await admission.accepted_message(tx, "leaf")
            assert saved and saved[0].state == "cancelled"
