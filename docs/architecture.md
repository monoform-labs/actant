# Runtime architecture

This guide is the code-reading map for Actant. It explains not only which
components exist, but where execution crosses a durability boundary and which
component owns each decision.

If you only need the vocabulary, begin with [core concepts](concepts.md). If
you are trying to change or debug the runtime, start here.

## The shortest accurate model

Actant uses one logical Temporal workflow ID for each `(agent_id, thread_id)`.
Executions close when idle; later messages reopen the same logical thread.
The database holds the truth: what was said, what ran, and what is still owed. The
workflow decides what runs next, and activities do it. A signal carries no facts, only
"go and read your rows", so one that is lost or repeated does no harm.

```text
AgentRuntime (client API)
    |
    | store the message, then signal-with-start / resolve signal / cancel signal
    v
AgentThreadWorkflow (durable decisions)
    |
    | schedules and awaits
    v
TemporalRuntimeActivities (side effects)
    |
    +-- model provider
    +-- tools
    +-- projection stores
    +-- lifecycle events and stream listeners
```

The central invariant is:

> Tool calls emitted by one agent turn progress independently, but the
> next agent turn cannot start until every call in that group has reached a
> terminal result and the group has been finalized into the transcript.

## Read the implementation in this order

1. `actant/runtime/temporal/workflow.py`
   - `AgentThreadWorkflow.run`: lifetime of a thread.
   - `AgentThreadWorkflow._run_agent`: orchestration for one agent run.
   - `AgentThreadWorkflow._run_tool_group`: the group barrier.
2. `actant/runtime/temporal/activities/`
   - `runs.py`: run lifecycle and one model turn.
   - `compaction.py`: context summaries, and when a turn needs one.
   - `tools.py`: admission, execution, resolution, and group finalization.
   - `threads.py`: thread-level cancellation repair.
   - `context.py`: dependencies shared by worker-bound activities.
3. `actant/runtime/runtime.py`
   - `AgentRuntime`: commands, queries, and worker polling.
4. `actant/runtime/temporal/types.py`
   - Serializable payloads crossing workflow/activity boundaries.
5. `actant/runtime/interfaces/stores.py`
   - Projection-store contracts.
6. `actant/runtime/stores/postgres/`
   - `models.py`: schema and Alembic metadata.
   - `stores.py`: queries and transaction boundaries.
   - `conversion.py`: pure row/domain translation.
7. `actant/runtime/events/`
   - Optional live event and model-stream observers.

The public entry point is `actant/runtime/runtime.py`. It deliberately contains
command and worker wiring; durable orchestration stays in the workflow.

## Agent thread, run, turn, and group

```text
agent thread (stable workflow ID; executions close when idle)
└── agent run (one end-to-end activation)
    ├── agent turn 1 (one model invocation)
    │   └── tool group
    │       ├── tool call A
    │       └── tool call B
    ├── agent turn 2
    └── ...
```

- An **agent thread** remains addressable between user messages.
- An **agent run** starts when the thread has queued messages, advances through
  turns and tool groups, and ends on completion, exhaustion, failure, or
  cancellation.
- An **agent turn** is one model call and its assistant output.
- A **tool group** contains every tool call emitted by the same agent turn.

All calls in a group share a `group_id`. Every persisted call also carries the
`run_id` and `turn_id` that produced it.

## The workflow algorithm

The following pseudocode mirrors `AgentThreadWorkflow` intentionally. Keep the
documentation and method order aligned when changing the algorithm.

```python
open_thread()  # settles what an execution that was ended from outside left undone
while True:
    run = start_run()  # with its agent's settings and turns, kept to the run's end
    if not run:  # no message is owed a run
        break

    turns_remaining = run.max_turns
    while turns_remaining > 0:
        turn = await run_turn()  # takes the queued messages
        if turn.compaction:
            await compact_context(turn.compaction)
            turn = await run_turn(compacted=True)
        turns_remaining -= 1

        if turn.has_no_tool_calls:
            break

        should_stop = await run_tool_group(turn.tool_calls)
        if should_stop:
            break

    finalize_run()
    apply_thread_cancellation()  # only after a cancel: children, open calls, sandbox
    notify_run_completed()  # only with a completion handler
    settle_run()  # nothing more is owed for it
    rotate_temporal_history_if_needed()
```

The settings are the agent's (`AgentSettings`, the part of `AgentDefinition` a workflow
needs) and come from the worker that resolves it. Whoever starts the workflow, a sender
or a worker's recovery scan, sends none.

`run_turn` is an activity because it loads projections, calls the model,
streams provider output, and persists the resulting assistant message. The
workflow sees only its durable `TurnResult`. When the worker has a `TurnGate`,
`run_turn` consults it before the model call; a refusal returns a `TurnResult`
with a `stop_reason` and no model call, which ends the run as exhausted.
With `context_compaction`, `run_turn` also measures the request before sending
or storing anything; one that would cross a limit returns a `TurnResult` with
`compaction` set, and the workflow summarizes (`compact_context`, which appends
a compaction row) and runs the same turn again, whose new messages land after
that row.

### Tool-group algorithm

For every tool call in one turn:

```text
1. For every call, at once:
   admit_tool
   EXECUTE -> execute_tool
   AWAIT_HUMAN  -> suspend until the call's answer is stored, then resolve_tool
   DENY -> nothing more; admission already stored a terminal result
2. Wait for every call.
3. Run finalize_tool_group once.
4. Return control to the agent run for its next agent turn.
```

A call slow to be admitted holds up no other. Completion order does not
control transcript order: `finalize_tool_group` materializes results in a
deterministic order after the whole group has resolved.

For a mixed group, the timeline can be:

```text
time --->

allowed call:   admit -- execute ---------------- completed
deferred call:  admit -- AWAIT_HUMAN ........ approve -- completed
group barrier:  ================================== open
next agent turn:                                  start
```

The allowed call does not wait for the deferred call before executing. The
agent does wait before starting another agent turn.

## Deferred resolution

Deferred tools use a durable workflow signal and condition:

1. Admission persists `WAITING` and publishes the wait request.
2. The workflow suspends on `workflow.wait_condition`; no Python task or
   worker slot remains occupied.
3. `AgentRuntime.resolve_tool_call` stores the answer on the call's row, where the first
   one stands, then signals the thread's workflow with the call's id.
4. A `resolve_tool` activity reads the answer, transforms it and persists the result.
5. The group barrier closes only when every sibling outcome is terminal.

Signals may arrive before the workflow reaches its condition. Temporal retains
them in workflow history, so deferred resolution has no registration race and
requires no polling.

## Activity contracts

Temporal gives an activity a durable scheduled/completed boundary. It does not
make several external side effects one database transaction. Each activity
therefore needs an explicit idempotency expectation.

| Activity | Responsibility | External effects | Idempotency key/expectation |
|---|---|---|---|
| `start_run` | Resolve the agent, open a projected run | Thread/run writes | `run_id`; a run opened again is the same run |
| `run_turn` | Produce one agent turn | Message reads/writes, model call, live events | `turn_id` identifies the logical turn; model calls are not inherently idempotent |
| `admit_tool` | Classify one call | Tool construction/policy, tool-call write, event | `tool_call_id`; terminal failure conversion at activity boundary |
| `execute_tool` | Run one allowed call | Arbitrary tool side effect, tool-call write, event | Tool implementations own external idempotency; a call lost with its worker is reported as interrupted unless the tool is `retry_safe` |
| `resolve_tool` | Apply an external resolution | Tool-call write, resolved event | `tool_call_id`; the first stored answer stands; a tool that is not `retry_safe` is not run again after a lost worker |
| `finalize_tool_group` | Append tool results | Message writes, resolved events | `group_id`; message stores must prevent duplicate materialization |
| `finalize_run` | Close run projection | Run/thread writes; the completion event when no handler is set | `run_id`; terminal writes are repeatable |
| `open_thread` / `settle_run` | List the ended runs still owed their follow-ups, with the agent's settings to do them with; mark one as owed nothing | Run writes | `run_id`; repeatable |
| `notify_run_completed` | Tell the completion handler, when one is set | The handler's own effects, completion event | `run_id`; handlers must be idempotent |
| `apply_thread_cancellation` | Repair open projected state | Run/thread/tool/message writes | Thread identity; explicitly idempotent |

Activity code converts expected tool/admission failures into typed outcomes so
one failed tool does not fail the entire workflow task. Infrastructure failures
that escape an activity still follow its configured Temporal retry policy.

## Tool-call states and continuation

Names are defined in `actant/tools/calls.py`; the important semantic
distinction is terminal versus non-terminal.

| State | Meaning | Group may treat this call as resolved? |
|---|---|---:|
| `REQUESTED` | Recorded but not classified | No |
| `RUNNING` | Allowed and executing | No |
| `WAITING` | Awaiting an external result | No |
| `COMPLETED` | Successful result persisted | Yes |
| `BLOCKED` | Admission rejected; error result persisted | Yes |
| `FAILED` | Execution/resolution error persisted | Yes |

Failure is terminal, not invisible. The transcript must receive one tool-result
message for every tool call the model emitted; otherwise the next provider call
would see an invalid assistant/tool-message sequence.

## Three kinds of state

### Temporal workflow state

Authoritative for execution: which step comes next,
pending resolution signals, and whether the group barrier has closed. Workflow
code must stay deterministic because Temporal reconstructs it by replay.

### Projection-store state

Authoritative for product reads: threads, runs, messages, tool-call status,
wait requests, and results. APIs and viewers query these
stores instead of replaying workflow history.

It is also authoritative for messages and for whether a run is open. A message is a row
before the workflow hears of it. Its `position` is its place in the transcript, given when a
turn reads it: a message sent while a tool runs belongs after that tool's result, so its place
is not the time it was sent. Without one it is queued. Its `run_id` is the run opened for it;
without one it is owed a run.

A thread has at most one open run, held by a unique index. An ended run with no `settled_at`
is still owed its follow-ups. One scan in each worker (`attend_every_s`) starts, or signals
again, the threads of its queue that are owed something.

Every write that opens, advances or ends a run holds the lock on the thread's row. A turn's
answer, tool calls and counts are saved together, once, and only while its run is open, so a
reply that arrives after a cancel is refused. The first end a run is given stands. A child
thread is stored with its first message, and only while the parent's run that asked is open.

### Sandboxes

`actant.infra.sandbox` knows nothing of threads, runs or Temporal workflows, and a test keeps
its imports that way. The runtime holds a sandbox id and asks a `SandboxRegistry` to open,
attach or close it. The registry owns the record of which backend sandbox an id has: a close
stops that sandbox before forgetting the record, and raises if it could not.

### Live events

Hooks and stream listeners are low-latency notifications. Consumers must assume
events can be missed or duplicated and reload projections on reconnect.

Live events must not become the only mechanism for a durable coordination
decision. In particular, parent/subagent completion should ultimately be owned
by durable orchestration rather than by an SSE-publishing hook.

## Lifecycle and stream events

An activity-scoped event publisher reports persisted lifecycle facts and implements
`StreamListener` for provider deltas. Both paths use the same explicit application
`EventSink`, immutable turn identity, and exception boundary.

```text
provider deltas -----------+
                          +--> EventSink --> application UI/telemetry
persisted lifecycle ------+
```

Good consumers include SSE/websocket publication, telemetry, audit feeds, and
non-critical notifications. Event adapters should not duplicate canonical message
writes. A reconnecting consumer loads stores first and then resumes live event
consumption.

## One runtime

`AgentRuntime` owns submission, observation, and `run_worker()`. API and execution processes
use the same class with different dependencies. Temporal is the only executor.
An injected client carries namespace, interceptors, TLS, and authentication; Actant does not
open a hidden second connection. Execution resolves agent definitions asynchronously.

Activity groups compose an `ActivityContext`; none inherits other groups. Media resolution
runs before model requests, outside workflow orchestration. Existing stores and SQL models
remain the canonical transcript and projection interface.

## Subagents

A deferred `TaskTool` makes a parent tool call wait while another thread runs.
The parent/child relationship includes:

- parent thread ID;
- parent tool-call ID;
- child thread ID;
- child agent identity.

Child lifecycle and streaming events may be dual-published to the root thread
for UI display. Event routing is not the same thing as durable parent
resolution. A `RunCompletionHandler` runs inside the retryable run-finalization
activity and derives parent linkage from projections. The in-memory registry
can therefore be rebuilt after restart without deciding whether the parent may
resume.

See [subagents](subagents.md) for the public patterns and
[coordinator guide](coordinator-guide.md) for application wiring.

## Tests by layer

`tests/layers/` states what each layer promises, one behavior per test, so a failure names the
layer that broke.

| File | Layer | What is real |
|---|---|---|
| `test_rows.py` | Stores: facts are saved whole, whoever writes first | Postgres |
| `test_steps.py` | Activities: one run again leaves the same rows | Postgres |
| `test_order.py` | Workflow: what runs next, and beside what | Temporal |
| `test_client.py` | `AgentRuntime`: rows first, signals after | Postgres |

The other runtime tests drive the layers together.

## Change checklist

When changing orchestration code, answer these questions in the pull request:

1. Which component is authoritative for the new state?
2. Can the operation be replayed or retried safely?
3. Can a worker disappear after the external effect but before completion is
   recorded?
4. Does every emitted tool call still receive exactly one transcript result?
5. Can one waiting sibling prevent another sibling from starting?
6. Can the next agent turn begin before every group member is terminal?
7. Does cancellation reconcile Temporal and projection state?
8. Can the UI reconstruct the same state without receiving live events?
