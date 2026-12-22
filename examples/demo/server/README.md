# Actant Demo Server

Minimal FastAPI + SSE server demonstrating the Actant runtime. Wraps
one `AgentRuntime` polling Temporal behind a small
HTTP/SSE API.

## Prerequisites

1. A local Temporal cluster (from the repo root:
   `actant server start --port 27233 --ui-port 28233`).
2. For a live model, copy [the example](.env.example) to
   `examples/demo/server/.env` and fill in `ACTANT_MODEL` and the matching
   API key. Select the provider in the shell when starting the demo from
   the repo root.

   ```bash
   ACTANT_PROVIDER=anthropic just demo  # or openai / gemini
   ```

The repository's `just demo` and `just demo-server` commands default to the
deterministic local model even if API keys exist in your shell. It exercises
streaming, deferred approvals, multiple-choice questions, and background delegation.
Set `ACTANT_PROVIDER` explicitly to opt into a live provider.

Try asking it to help choose a pizza, then ask for the weather in New York,
London, and Tokyo. The first request pauses for a real UI choice; the second
produces three independently approved tool calls in one agent turn. Stop the
run before the last approval, then continue on the same thread.

## Run

```bash
cd examples/demo/server
uv sync
uv run python -m uvicorn app.main:app --port 8181 --reload
```

Open `http://localhost:8181/docs` for the OpenAPI page.

### Existing demo databases

Finish open approvals and runs on the old version before switching to
the new runtime. Stop the old server and back up the Postgres database.
Then run `just demo` from the repository root. The server runs
Actant's Alembic migrations before it starts the worker, including for older
demo volumes created without a revision marker. Keep the volume and its
history. The demo expects its own Postgres database.

The old demo recorded cancellation notices even though it had no
cancellation listener. Only notices matching a fully confirmed stop are
archived by the demo. Other pending work blocks the
[one-way upgrade](../../../docs/actant-runtime-guide.md#moving-from-the-inbox-to-the-message-queue).

The server checks the upgraded tables before committing the transaction.
If the layout is unrecognized, check `ACTANT_DEMO_DATABASE_URL` and back up
the database before investigating the schema. Do not stamp the latest
revision manually or delete the volume to bypass a failed check.

## API

| Method | Path | Body | Purpose |
|---|---|---|---|
| `GET` | `/api/agent` | — | Single agent metadata (name, model, tools). |
| `POST` | `/api/threads/{thread_id}/messages` | `{"content": str, "request_id": str}` | Use a new ID for each send. Reuse it only to retry the same input on the same thread. |
| `GET` | `/api/threads/{thread_id}/events` | — | SSE stream of raw runtime hook events. |
| `GET` | `/api/threads/{thread_id}/state` | — | Current thread state snapshot. |
| `DELETE` | `/api/threads/{thread_id}` | — | Cancel an in-flight thread. |
| `POST` | `/api/threads/{thread_id}/tool_calls/{tool_call_id}/resolve` | `{"approved": bool, "answer": str, "payload": object}` | Resolve a deferred (WAIT) tool call. |

HTTP 202 means the message is saved, including when `delivery` is `pending`
and the worker still needs to reach Temporal. A changed message with the
same ID returns 409. Omitting the ID creates a new input on every POST.

## SSE event types

The stream emits runtime events routed by the demo EventSink. Each frame
has `event: <type>` and `data: <json>` where the JSON is
`{"type", "thread_id", "data"}`. Event types:

- `assistant_message` — finalised assistant message (content + tool_calls).
- `turn_start` — a new turn begins.
- `tool_call` — assistant requested a tool.
- `tool_result` — tool returned a result.
- `tool_waiting` — tool admission deferred; resolve via the POST above.
- `tool_resolved` — a previously waiting tool completed.
- `complete` — run finished (success or otherwise).
- `error` — runtime error.

## Environment

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` | — | Pick which provider to use; first one set wins. |
| `ACTANT_PROVIDER` | auto | Force `fake`, `anthropic`, `openai`, or `gemini`. |
| `ACTANT_MODEL` | required for real providers | Model id supported by the selected provider. |
| `ACTANT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowlist for the demo UI dev server. |
