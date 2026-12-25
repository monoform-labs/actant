"""Real worker processes killed with SIGKILL in the middle of parallel groups: other workers
finish every thread, each call is answered once, and nothing unsafe runs twice."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

from temporalio.client import Client

import killed_worker
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.stores import RuntimeStores
from actant.runtime.temporal.activities.tools import TOOL_INTERRUPTED
from actant.runtime.types.threads import RunStatus
from runtime_fixtures import postgres_stores

_THREADS = [f"t{i}" for i in range(4)]
_ALL = killed_worker.CALLS * killed_worker.TURNS


async def test_threads_outlive_the_workers_killed_under_them(
    temporal_address: str, tmp_path: Path
) -> None:
    schema, log = "test_" + uuid4().hex, tmp_path / "log"
    log.touch()
    env = {
        **os.environ,
        "QUEUE": schema,
        "SCHEMA": schema,
        "TEMPORAL": temporal_address,
        "LOG": str(log),
    }
    workers: list[asyncio.subprocess.Process] = []

    async def start() -> None:
        script = str(Path(killed_worker.__file__))
        workers.append(await asyncio.create_subprocess_exec(sys.executable, script, env=env))

    def lines() -> list[list[str]]:
        return [line.split() for line in log.read_text().splitlines()]

    async def busy() -> asyncio.subprocess.Process:
        """Whichever worker is the first to begin three more calls."""
        begun = len(lines())
        async with asyncio.timeout(30):
            while True:
                calls = Counter(int(pid) for *_, pid in lines()[begun:])
                for worker in workers:
                    if worker.returncode is None and calls[worker.pid] >= 3:
                        return worker
                await asyncio.sleep(0.02)

    async with postgres_stores(schema) as stores:
        try:
            await asyncio.gather(start(), start())
            client = await Client.connect(temporal_address)
            runtime = AgentRuntime(
                client=client, stores=stores, config=TemporalRuntimeConfig(task_queue=schema)
            )
            ids = [await runtime.send_message(killed_worker.AGENT, t, "go") for t in _THREADS]
            for _ in range(2):  # each while calls of its own are running
                doomed = await busy()
                doomed.send_signal(signal.SIGKILL)
                await doomed.wait()
                await start()
            results = (client.get_workflow_handle(i).result() for i in ids)
            await asyncio.wait_for(asyncio.gather(*results), 60)
            for thread in _THREADS:
                await _check(stores, thread, lines())
        finally:
            for worker in workers:
                if worker.returncode is None:
                    worker.kill()
                await worker.wait()


async def _check(stores: RuntimeStores, thread: str, lines: list[list[str]]) -> None:
    [run] = await stores.runs.list_for_thread(killed_worker.AGENT, thread)
    assert run.status is RunStatus.IDLE
    messages = await stores.messages.list_for_thread(killed_worker.AGENT, thread)
    group = ["assistant"] + ["tool"] * killed_worker.CALLS
    assert [m.role for m in messages] == ["user", *group * killed_worker.TURNS, "assistant"]
    answers = {str(m.tool_call_id): str(m.content) for m in messages if m.role == "tool"}
    assert len(answers) == _ALL
    ran = Counter((name, n) for name, t, n, _ in lines if t == thread)
    for (name, n), times in ran.items():
        assert times == 1 or name == "again", f"{name} {n} ran {times} times"
    asked = [call for m in messages for call in m.tool_calls or []]
    assert len(asked) == _ALL
    for call in asked:
        name, answer = call.function.name, answers[call.id]
        n = json.loads(call.function.arguments)["n"]
        done = f"{name} {n}" in answer
        assert done or (name == "once" and TOOL_INTERRUPTED in answer), answer
