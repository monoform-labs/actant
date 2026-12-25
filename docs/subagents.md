# Subagents

An agent delegates with a tool, `task`. The subagent works on a thread of its own, durable like
any other, while its parent carries on. When it finishes, the runtime messages the parent.

```python
from actant.tools import Subagent, ToolRegistry, subagent_tools

tools = ToolRegistry(
    subagent_tools(
        [
            Subagent("researcher", "Collects and compares evidence."),
            Subagent("builder", "Writes and runs code.", shares_sandbox=True),
        ]
    )
)
```

Give these tools to the parent's `AgentDefinition`. `resolve_agent` returns the subagents'
definitions like any other agent's. There is nothing else to implement.

| Tool | What it does |
|---|---|
| `task(subagent, message)` | Starts one and returns its thread id at once |
| `check_subagent(thread_id)` | Its status, turn count and last words |
| `message_subagent(thread_id, message)` | Tells it something more; a finished one starts again |
| `stop_subagent(thread_id)` | Cancels it |

A parent can hold several at once. It finds only its own: another thread's id is refused.
Delegation is one level deep, so a subagent that calls `task` is refused. Cancelling a parent's
run stops the subagents that run sent work to.

## The report

Each time a subagent's run ends, its parent gets one message, tagged `subagent_run:<run id>`: the
subagent, its thread, how the run ended and why, the last thing it said, and the names of the
files it delivered. It wakes a parent that has finished. A parent that was cancelled keeps the
message and starts nothing. A subagent that was stopped sends no report.

The app's `RunCompletionHandler` runs first, so what it stores is there when the parent wakes.

## Sharing the sandbox

A `Subagent(shares_sandbox=True)` works in its parent's sandbox. It can read all of it and write
only in `agents/<thread id>`, as a Unix user of its own ([Per-agent write
access](tools-guide.md#per-agent-write-access)); its first message says so. The parent owns the
sandbox. The subagent never closes it, and one it still works in is not closed when a run of the
parent is cancelled. Any other subagent has the sandbox its own definition declares.

## Your app's own record

`subagent_tools(subagents, register=...)` calls `register(name, thread_id, ctx)` before the
subagent starts. Store who owns the thread there and return the agent id to run it as. Without
it the subagent's name is its agent id. A `register` that raises starts nothing, and the parent's
model is told why.

## Showing it

The `task` result names the subagent's thread as `sub_thread_id`. A subagent's events are
published under its own thread; an `EventSink` can route a copy to the parent's by the stored
`parent_thread_id`, as the [demo](https://github.com/monoform-labs/actant/tree/main/examples/demo) does.
