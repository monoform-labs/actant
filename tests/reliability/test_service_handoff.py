"""Handoff after the host answers and before Actant records that answer."""

import asyncio
from dataclasses import replace

import pytest
from temporalio.testing import ActivityEnvironment
from test_admission_proof import requested
from test_effect_claims import claim
from actant.runtime.temporal.types import AdmitInput, ExecuteInput

from actant.infra.sandbox import Endpoint, RemoteRunner, host
from actant.runtime import effects, tool_effect
from actant.tools.service import ServiceTool


@pytest.mark.parametrize("state", ["retained", "restart", "evict", "preparing", "unknown"])
async def test_service_recovery_cannot_reissue_an_action(stores, monkeypatch, state):
    placed = []

    class Place:
        async def place(self) -> str:
            placed.append(True)
            return "accepted"

    serving = host.Host({"s": Place})

    async def connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await serving.connection(reader, writer)

    server = await asyncio.start_server(connect, "127.0.0.1", 0)
    endpoint = Endpoint(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    async with server, RemoteRunner(endpoint, "s", "k") as runner:
        _, tools = await requested(stores, ServiceTool(Place, "place", runner))
        assert (await tools.admit_tool(AdmitInput("a", "t", "r", "call"))).decision == "execute"
        record = await stores.tool_calls.get("call")
        operation = effects.operation_id(record)
        if state == "preparing":
            assert await claim(stores, record, safe=True)
        elif state != "unknown":

            async def lose(*args, **kwargs):
                raise ConnectionError("lost before saving result")

            with monkeypatch.context() as before:
                before.setattr(effects, "finish", lose)
                with pytest.raises(ConnectionError, match="lost before"):
                    await tools.execute_tool(ExecuteInput("a", "t", "r", "call"))
            assert placed == [True]
            if state == "evict":
                monkeypatch.setattr(host, "KEEP_FINISHED_S", 0)
                await serving.cancel("drop")
                assert list(serving.calls) == ["drop"]
            elif state == "restart":
                for writer in list(serving.writers):
                    writer.close()
                    await writer.wait_closed()
                serving = host.Host({"s": Place})

        retry = ActivityEnvironment()
        retry.info = replace(retry.info, attempt=2)
        result = await retry.run(tools.execute_tool, ExecuteInput("a", "t", "r", "call"))
        assert placed == ([] if state == "unknown" else [True])
        current = await tool_effect(stores, "a", "t", "call")
        assert current
        if state in ("preparing", "retained"):
            assert result.status == current.state == "completed"
            assert list(serving.calls) == [operation]
        else:
            assert result.status == "failed" and current.state == "unresolved"
            assert operation not in serving.calls
