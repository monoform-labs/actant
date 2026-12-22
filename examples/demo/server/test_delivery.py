"""HTTP acceptance must survive a lost Temporal acknowledgement."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from temporalio.service import RPCError, RPCStatusCode

from actant.runtime import AgentRuntime
from actant.runtime.exceptions import MessageConflict
from app.routes import AGENT_ID, router


class DeliveryTest(IsolatedAsyncioTestCase):
    async def test_retry_after_lost_wake_uses_the_same_key_and_workflow(self) -> None:
        temporal = AsyncMock()
        temporal.start_workflow.side_effect = RPCError(
            "unavailable", RPCStatusCode.UNAVAILABLE, b""
        )
        enqueue = AsyncMock(return_value=True)
        stores = SimpleNamespace(messages=SimpleNamespace(enqueue=enqueue))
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
            self.assertEqual(enqueue.await_args.kwargs["key"], "demo/one")
            self.assertEqual(
                pending.json()["run_id"], temporal.start_workflow.await_args.kwargs["id"]
            )
            temporal.start_workflow.side_effect = None
            retry = await client.post(path, json=body)
            self.assertEqual(retry.status_code, 202)
            self.assertEqual(retry.json()["run_id"], pending.json()["run_id"])
            self.assertEqual(enqueue.await_args.kwargs["key"], "demo/one")
            enqueue.side_effect = MessageConflict()
            conflict = await client.post(path, json={**body, "content": "changed"})
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual(temporal.start_workflow.await_count, 2)
            enqueue.side_effect = None
            repeat = await client.post(path, json={**body, "request_id": "two"})
            self.assertEqual(repeat.status_code, 202)
            self.assertEqual(enqueue.await_args.args[:2], (AGENT_ID, "example"))
            self.assertEqual(enqueue.await_args.kwargs["key"], "demo/two")
