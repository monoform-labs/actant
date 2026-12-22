"""HTTP acceptance must survive a lost Temporal acknowledgement."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime import AgentRuntime
from actant.runtime.stores import InMemoryRuntimeStores
from app.routes import AGENT_ID, router


class DeliveryTest(IsolatedAsyncioTestCase):
    async def test_retry_after_lost_wake_retains_one_input(self) -> None:
        temporal = AsyncMock()
        temporal.start_workflow.side_effect = RPCError(
            "unavailable", RPCStatusCode.UNAVAILABLE, b""
        )
        stores = InMemoryRuntimeStores()
        runtime = AgentRuntime(client=temporal, stores=stores)
        app = FastAPI()
        app.include_router(router)
        app.state.coordinator = SimpleNamespace(runtime=runtime, stores=stores)
        path = "/api/threads/example/messages"
        body = {"content": "hello", "request_id": "one"}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://demo") as client:
            pending = await client.post(path, json=body)
            self.assertEqual(pending.status_code, 202)
            self.assertEqual(pending.json()["delivery"], "pending")
            temporal.start_workflow.side_effect = None
            temporal.start_workflow.return_value = SimpleNamespace(result_run_id="wf")
            retry = await client.post(path, json=body)
            self.assertEqual(retry.status_code, 202)
            self.assertEqual(retry.json()["run_id"], pending.json()["run_id"])
            conflict = await client.post(path, json={**body, "content": "changed"})
            self.assertEqual(conflict.status_code, 409)
            async with stores.thread_transaction(AGENT_ID, "example") as tx:
                self.assertEqual(len(await tx.receipts.ordered("inbox")), 1)
            repeat = await client.post(path, json={**body, "request_id": "two"})
            self.assertEqual(repeat.status_code, 202)
            async with stores.thread_transaction(AGENT_ID, "example") as tx:
                self.assertEqual(len(await tx.receipts.ordered("inbox")), 2)
