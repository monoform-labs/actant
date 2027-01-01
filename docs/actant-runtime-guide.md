# Actant runtime guide

Actant uses one Temporal workflow for each `(agent_id, thread_id)`. Client code
signals workflows; worker code hosts the model, tools, stores, and activities.

Read [core concepts](concepts.md) first if thread, run, and turn are not yet
familiar.

## Sandboxes and artifacts

Tools that run code get a per-thread sandbox from the worker (see the tools
guide). Wire the backends and the artifact sink on the worker:

```python
from pathlib import Path
from actant.runtime import AgentRuntime
from actant.infra.sandbox.local import LocalSandboxProvider
from actant.infra.sandbox.registry import SandboxRegistry

runtime = AgentRuntime(
    client=client,
    stores=stores,
    resolve_agent=resolve_agent,
    sandboxes=SandboxRegistry(
        {"local": LocalSandboxProvider(Path("/srv/agent-workspaces"))}, stores.sandboxes
    ),
    artifact_sink=sink,
)
```

Sandbox providers are explicit, caller-owned dependencies. `actant[modal]` adds
`ModalSandboxProvider`. Tool execution location does not change the Temporal runtime.

Run `alembic upgrade actant@head` to apply Actant's schema.

## Install

Install the provider-neutral runtime plus the model SDKs your worker uses:

```bash
pip install actant
pip install "actant[openai]"  # choose only the provider extras you need
```

Actant does not select a “latest” model. Pass a model ID from application
configuration to the corresponding provider adapter.

### Bounded model calls and final turns

`OpenAIProvider(idle_s=60, reasoning_idle_s=180, turn_s=240, attempts=3)` bounds a
whole completion, including retries, backoff, and rate-limiter waits, to `turn_s`
seconds. Opening the stream, and any silence while a message or tool call is
streaming, has an `idle_s` deadline. A reasoning model emits no events while it
thinks, so silence outside an open output item has the longer `reasoning_idle_s`
deadline. Only transient failures retry within the budget: timeouts, connection
errors, 408/409/429/5xx, `server_error` or `rate_limit_exceeded` failures, a stream
error that names no code or type, a stream that closes before its terminal event, and tool-argument whitespace loops. An
`incomplete` response (max output tokens, content filter) or any other failure
raises at once. The SDK's own retries are disabled, and each attempt takes its own
rate-limiter reservation. Only a completed attempt produces the canonical assistant
message and usage record; before a retry the listener receives `on_stream_reset()`
(published as `stream_reset`), and consumers drop the deltas they have shown.

Set `AgentDefinition.final_tools=("edit", "finish")` to constrain the last turn
of each run, on any model. The model still gets every tool, and a short note names
the ones it may call. OpenAI and Gemini are also told to call one of them; Claude has
no such request. The cached prompt holds on OpenAI and Claude; Gemini read none of it
on the last turn of the one run measured. A call to another tool is answered
with an error that says why, and the allowed calls beside it run. A turn that calls
no tool ends as any other turn does. The names must be registered and allowed;
otherwise the definition raises `ValueError`.

## Start Temporal locally

The installed CLI can manage a Docker-backed Temporal server for development:

```bash
actant server start
```

It listens on `localhost:7233`, with the Temporal UI at
`http://localhost:8233`. It stays attached by default so you can see its logs
and stop it with `Ctrl-C`. Pass `--detach` to run it in the background; then use
`actant server status` to inspect it and `actant server stop` to stop it while
retaining its data. `actant server reset` stops it and deletes that data.

This command is a local convenience, not the production deployment model.
Production clients and workers should connect to an independently managed
Temporal service through an injected Temporal `Client`. `TemporalRuntimeConfig` controls queue and lifecycle policy.

For local overrides, `server start` accepts `--port`, `--ui-port`, and
`--no-ui`. Options placed before the action select a different Compose file,
project, or compatible command:

```bash
actant server start \
  --compose-file ./temporal.yml \
  --project-name my-temporal \
  --compose-command "podman compose"
```

Every override also has an environment form; run `actant server --help` and
`actant server start --help` for the complete surface.

## Define an agent

```python
from actant import AgentDefinition
from actant.llm.providers import OpenAIProvider
from actant.tools import ToolRegistry

llm = OpenAIProvider(model_id=settings.model_id)
agent = AgentDefinition(
    id="assistant",
    name="Assistant",
    persona="You are a careful assistant.",
    llm=llm,
    tools=ToolRegistry([]),
)
agents = {agent.id: agent}


async def resolve_agent(agent_id: str, thread_id: str) -> AgentDefinition:
    return agents[agent_id]
```

How the agent runs is part of its definition, as keyword arguments: `max_turns_per_thread`,
`interleave_inbox`, `context_compaction`, `activity_timeouts` and
`external_resolution_timeout_seconds` (`ActivityTimeouts` and `CompactionConfig` are in
`actant.settings`). The worker reads them as each run opens, and the run keeps them to its
end. A process that only sends messages neither needs nor sets them.

Use an explicit application setting for `model_id`. Provider model catalogs
change independently of Actant releases.

## Create the runtime

```python
from actant.runtime import AgentRuntime, TemporalRuntimeConfig
from actant.runtime.stores import SQLAlchemyRuntimeStores, create_schema
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

engine = create_async_engine("postgresql+asyncpg://actant:actant@localhost:55436/actant")
await create_schema(engine)
stores = SQLAlchemyRuntimeStores(async_sessionmaker(engine, expire_on_commit=False))
config = TemporalRuntimeConfig(
    address="localhost:7233",
    namespace="default",
    task_queue="actant-runtime",
)
from temporalio.client import Client

client = await Client.connect(config.address, namespace=config.namespace)
runtime = AgentRuntime(client=client, stores=stores, config=config)
```

Actant keeps its projections in PostgreSQL. `actant server start` runs one for local
work at the address above. `create_schema` suits local work and tests; a deployed
application runs the shipped migrations instead.

## Migrating the schema

Actant ships migrations for its runtime and sandbox tables on the `actant`
Alembic branch. The revision files live in the installed package.

### Moving from the inbox to the message queue

Revision `3f9a6c0d71be` follows `962b5b472b9e`. Databases on `2c17f5c373e8`
or any of the four intervening revisions use the same forward upgrade.
Rehearse on a restored copy before scheduling the cutover. The new worker
cannot replay the old Temporal histories.

1. Pause new submissions. Leave the old workers and approval endpoints
   running until open runs, tools and deliveries finish. Check for active
   workflows in Temporal too. Let admitted notes finish and record pending
   notes on idle threads with `record_notes` before stopping the old runtime.
   Reconcile unresolved effects and release owned sandboxes.
2. Stop old workers and API writers. Take a restorable backup. Ensure
   the migration role can create a schema for archived records. Budget for
   an exclusive lock and a rewrite of the message positions.
3. Run `alembic upgrade actant@head` through the application's migration
   environment. A busy table, unfinished work or an unmatched message key
   stops the transaction. Resolve the reported issue on the old runtime
   before retrying. Never stamp past a failed migration.
4. Check `alembic current` and compare the thread and message counts with
   the backup. Previously visible messages must have positions. Check an
   old transcript and retry a keyed request on the rehearsal copy.
   Start the ported API and workers together, then reopen submissions.

The migration preserves the old transcript order, associates messages with
their recorded runs and transfers sender keys from turn receipts. If an
input was cancelled, failed or exhausted before a turn read it, its key
stays in the archive only. Reusing that key submits new work.

Historical receipts, run positions and lease IDs go to a separate schema named after
the original schema with the suffix `_actant_962b` when there is data to
archive. Include it in backups and apply the same retention and access
rules as for transcripts. Fresh databases need no archive.

The upgrade is one-way. To roll back before reopening writes, restore the
pre-upgrade backup and restart the matching application and worker versions.

### Embedding the migrations

An application keeps its own revisions on its own branch and embeds Actant's
as a second `version_locations` entry. Alembic resolves that while building
its `ScriptDirectory` -- before `env.py` is imported -- so set it on the config
before invoking a command:

```python
import os

from alembic import command
from alembic.config import Config
from actant.migrations import versions_path

config = Config("alembic.ini")
config.set_main_option(
    "version_locations", os.pathsep.join([local_versions, str(versions_path())])
)
config.set_main_option("path_separator", "os")

command.upgrade(config, "heads")
```

Note `heads`, plural. With two branches there is more than one head, and
`head` raises rather than picking one.

`path_separator = "os"` is what Alembic 1.16 and later call the option;
before that it was `version_path_separator`. Joining on `os.pathsep` rather
than a space matters for the same reason -- a space-separated value splits
apart if either path contains a space.

New application revisions need `--head` to say which branch they extend:

```
alembic revision --autogenerate --head app@head -m "a name"
```

Without it, Alembic does not guess and does not misplace the file -- it
aborts with "Multiple heads are present". `--version-path` is optional once
`--head` is given, since Alembic defaults it to the directory holding the
resolved head.

Leave Actant's tables out of the application's own `target_metadata`, and
exclude them from its autogenerate with `include_object`. A table present in
the database but absent from the metadata reads as "drop this table", and a
table in both branches gets migrated twice.

**Adopting this on a database that already has the tables** -- created by
`create_all`, or by the application's own migrations before Actant shipped
these -- means stamping the branch once rather than running it:

```python
command.stamp(config, "actant@head")
```

That records it as applied without re-issuing the DDL. Later Actant revisions
apply normally.

## Run a worker

Call `run_worker()` on the same `AgentRuntime` type to execute work. An API process
can use it only for commands; an execution process supplies an async resolver:

```python
from actant.runtime import AgentRuntime

runtime = AgentRuntime(
    client=client,
    stores=stores,
    resolve_agent=resolve_agent,
    config=config,
    event_sink=my_event_sink,
    event_source=my_event_source,
)
await runtime.run_worker()
```

Submission and execution can live in one service for local development or separate
processes in production. Every worker that may receive an activity must be able
to resolve the referenced agent definition and access compatible projection
stores.

## Send messages

```python
from uuid import uuid4

thread = runtime.thread("assistant", uuid4())
await thread.send("Hello")
```

Thread IDs are strings because they cross Temporal and persistence boundaries.
The handle accepts a UUID and normalizes it at the boundary. Generate IDs from
UUIDs (or an equivalently collision-resistant application scheme) instead of
using sequential labels in production.

`send` stores the message, then wakes the thread's workflow, starting it if it is closed.
A send that raises can be made again: pass a `key`, and the thread takes one message
however often it is sent. Should the sender stop between the two steps, a worker wakes the
thread after `attend_every_s`. Messages arriving while a run is active stay queued until
the next run. Set `AgentDefinition(interleave_inbox=True)` to hand them to
the model on the run's next turn instead: they land after that turn's tool
results, so the model never sees a user message between a tool call and its
result.

The call returns once the message is stored and the thread woken. Observe completion through events,
projections, or your application's event API rather than holding the request
open for the entire agent run.

## Inspect and cancel

```python
state = await thread.state()
messages = await thread.messages()
waiting = await thread.waiting_tools()
if state.current_run_id is not None:
    await thread.cancel(run_id=state.current_run_id)
```

State reads persisted projections, including total turns, current run, and cancellation.

For a Stop button, capture the run ID once. Send the same ID on every retry, even
if another run has started. This stops that run and the children it started.
Messages waiting for a later run stay queued.

`cancel()` stops **all current work** on each call, including subagents. In-flight
model requests and tools stop at their next heartbeat and their results are ignored.
Messages queued before a whole-thread cancel join the transcript unanswered. A
message sent after it starts a new run. For a message no person sent, such as a finished
subagent's result, pass `wake_cancelled=False`: a cancelled thread keeps it and stays stopped.

## Resolve deferred tools

```python
await thread.resolve(tool_call_id, approved=True, answer="Approved")
```

The answer is stored on the call, then the thread's workflow is signalled to read it. See
[pauses and deferred work](pauses-and-resume.md) for the full lifecycle.

## Workflow lifecycle

For each run, `AgentThreadWorkflow`:

1. opens a run through an activity, if any message is queued;
2. executes one agent turn through an activity, which takes the queued messages;
3. saves the answer and its tool calls together;
4. admits all emitted tool calls in parallel;
5. executes allowed calls and awaits deferred calls concurrently;
6. finalizes the tool-result group in transcript order;
7. repeats until completion, exhaustion, failure, or cancellation;
8. opens the next run, or closes when no message is queued.

A later message starts a new execution with the same logical thread ID and persisted history.

At a run boundary, sufficiently long workflow histories use Temporal
continue-as-new (`history_size_threshold`). Queued messages are rows, so nothing is
carried across. This rotation concerns Temporal's event history only;
the model's request is built from the stores and never changes because of it.
Reducing what the model sees is [context compaction](#context-compaction).

## Hooks and streaming

For application-facing live observation, consume typed thread events:

```python
async for event in thread.events():
    if event.type == "text_delta" and event.text:
        print(event.text, end="", flush=True)
    elif event.type == "tool_waiting":
        print(f"Approval needed: {event.tool_call_id}")
```

`AgentRuntime` reads from an explicit `event_source` and writes both lifecycle and
model-stream events to one explicit `event_sink`. Neither dependency is inferred from
stores. Applications adapt envelopes to their UI and owner/parent routing contracts.

Each event carries immutable activity identity. Use its `run_id`, `turn_id` and
`turn_index` rather than a process-local current-turn cache. Tool events include the
structured `result` for image and artifact adapters. `StreamListener` remains the LLM
provider callback contract; applications no longer construct hook/listener factories.

An agent's `stream_interval_s` is how often its streamed text is sent: every 16 ms unless you
set it. Raise it for an agent nobody watches word by word; 0 sends each fragment as it comes.

Events are observational. After reconnect, reload persisted messages and waiting tools
before resuming the stream. Do not duplicate transcript writes in an event adapter.

Use `RunCompletionHandler` for correctness-bearing work that must retry after a
run projection commits, such as resolving the parent of a completed subagent.
Pass it to `AgentRuntime`; unlike live events, handler failure keeps the
finalization activity incomplete and eligible for retry. Handlers must be
idempotent. A handler may message the thread whose run just ended: the message
opens that thread's next run, and the handler is not run again for it.

## Turn gate

Event sinks observe; they cannot stop a run. Tool admission decides one tool call at
a time, and a denied call still leaves the agent taking turns. To stop a run
before it spends a model call -- an organization is out of credit, a budget or
rate limit is reached -- pass a `TurnGate` to `AgentRuntime`:

```python
from actant.runtime import AgentRuntime, TurnStart


async def check_credit(turn: TurnStart) -> str | None:
    if await billing.balance_for(turn.agent_id, turn.thread_id) <= 0:
        return "credit balance exhausted"
    return None


runtime = AgentRuntime(
    client=client, stores=stores, resolve_agent=resolve_agent, turn_gate=check_credit
)
```

The gate runs in the turn activity before every model call, after the run's
inbound messages are persisted. `TurnStart` carries `agent_id`, `thread_id`,
`run_id`, `turn_id`, and `turn_index`. Returning `None` lets the turn proceed.
Returning a reason ends the run without calling the model: the run finalizes
`exhausted` with the reason as `stop_reason`, and `RunCompletion.stop_reason`
and `on_complete(reason=...)` receive it. The next message starts a new run,
which the gate sees again. The gate is worker configuration and never enters
workflow payloads. An exception it raises fails the turn, and the run finalizes
`failed`.

## Context compaction

Actant never truncates or rewrites a thread's context. The one reducer is a
summarizing compaction, and it is off unless the agent opts in:

```python
from actant import AgentDefinition
from actant.settings import CompactionConfig

# The limits are the model client's: a gateway that takes fewer images says so.
llm = OpenAIProvider(
    "gpt-x", client=client, max_images_per_request=50, context_window_tokens=1_000_000
)
agent = AgentDefinition(
    id="assistant",
    name="Assistant",
    persona="You are a careful assistant.",
    llm=llm,
    tools=tools,
    context_compaction=CompactionConfig(threshold=0.9, keep=["brief", "tool:read_checklist"]),
)
await runtime.thread(agent_id, thread_id).send(brief, tag="brief")
```

Before each model call, the turn activity measures the request it is about to
send: the last turn's reported input and output tokens plus an estimate of what
was added since, and an exact count of its images. When it would pass
`threshold` of the model client's `context_window_tokens`, or carry more than
its `max_images_per_request` images, nothing is sent or stored. The workflow runs
`compact_context`: one call on the agent's own model, with no tools, over the
context up to the last model reply, answering the built-in prompt (the goal,
decisions and why, what was verified, every open item, next steps, key facts,
and an index of notable images by id). That call carries no more than the last
request did, so it is under the image limit, and its output is capped to the
window's remaining margin. If it fails, the run fails; nothing is dropped.
`CompactionConfig(prompt=...)` replaces the built-in prompt with an app's own;
`compaction_instructions` on `AgentRuntime` appends to whichever is used.

The summary is stored as a compaction row in the transcript: a message with
`kind="compaction"` whose content is one `CompactionBlock` (the summary, the
message ids of the kept messages, the reason, and tokens and images before and
after). A `context_compacted` event carries the same. The turn then runs again,
and its new messages are stored after that row. From then on the model sees:

1. the system prompt;
2. the summary, as text;
3. the kept messages, in transcript order: for each tag in `keep`, the latest
   message with that tag, and the turn that was still open (an assistant tool
   call with its results, never split);
4. every message after the compaction row.

Tool results are tagged `tool:<tool name>`; an app tags what it sends with
`send(..., tag=...)`. A kept tool result whose call the summary replaced is
sent as a user message labelled as retained, its content verbatim: a tool
result without its call is rejected by providers, and replaying the old call
out of place (with its siblings and reasoning items) is not safe either.

### A faster summary

The summary call is the agent's own model by default. `summarizer` names a model client
the worker registers, configured for speed (low reasoning effort), and `summary_tokens`
caps its output, which is most of the call's time:

```python
agent = AgentDefinition(
    id="assistant",
    name="Assistant",
    persona="You are a careful assistant.",
    llm=llm,
    tools=tools,
    context_compaction=CompactionConfig(summarizer="fast", summary_tokens=8_000),
)
fast = OpenAIProvider("gpt-x", client=client, thinking_level="low")
runtime = AgentRuntime(
    client=temporal_client,
    stores=stores,
    resolve_agent=resolve_agent,
    summarizers={"fast": fast},
)
```

A reasoning model's thinking counts against the cap, so leave it room. A request the
summarizer cannot take is summarized on the agent's model, and a summary that reaches the
cap (or a summarizer that fails) is written again there with the default cap: a summary
is never cut short.

### Writing the summary ahead

A compaction at the threshold holds the turn that triggered it for as long as
the summary call takes (minutes on a long context). `background` writes it
ahead instead:

```python
CompactionConfig(threshold=0.9, background=0.5, keep=["tool:checklist"])
```

When a request passes `background` of the window, or of the image limit, the
turn still runs, and the workflow starts `summarize_context` beside the next
turns: the same summary call over everything before the open turn, storing
nothing. Turns keep running on the full context. At the first turn boundary
after it is ready, the next `run_turn` stores it as the compaction row before
anything else; every message the model sees after the summary's boundary is
kept, so nothing that arrived meanwhile is lost. If the thread goes idle first,
the workflow stores it before closing. One summary is written at a time. A
summary whose view was compacted meanwhile is dropped unstored, and a failed
one changes nothing. A turn that reaches `threshold` while a summary is being
written waits for that one rather than starting a second, then is measured
again; without one in flight it compacts as above.

`messages.list_for_model` reads exactly those rows: the latest compaction row,
then the rows at or after it plus the kept ones; `list_for_thread` remains the full transcript,
compaction rows included. Images before the row are not sent again;
`RecallImageTool(stores.messages)` gives the agent `recall_image(id)` to attach
one again from the asset store by the id the summary lists.

Each provider declares its own limits, so an app sets them only for a gateway that
takes less. `CompactionConfig(image_limit="drop_oldest", max_images=120)` starts
dropping old images sooner. The model keeps its thinking when one is dropped, except,
on Claude, the thinking bound to messages that changed, which the API leaves out.

## Production checklist

- Use durable projection stores shared by all workers.
- Embed Actant's migration branch, and upgrade to `heads` on deploy.
- Keep client and worker Temporal configuration identical.
- Make tool side effects idempotent where retries or operator actions matter.
- Choose external-resolution timeouts from product requirements.
- Rebuild or persist application-owned subthread registries.
- Reconnect UIs from projections, then resume live event consumption.
- Test cancellation and stale deferred resolution, not only happy paths.
- Pin provider SDK ranges and configure model IDs outside library code.

For a complete application composition, see the [demo server](../examples/demo/server/)
and [coordinator guide](coordinator-guide.md).
