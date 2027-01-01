# Actant Tools Guide

Tools are the app-owned capabilities an agent can call during a turn. Actant
provides the protocol, execution lifecycle, admission hooks, and result shape.
The product owns the actual behavior.

## Function tools

For most tools, decorate an annotated sync or async function:

```python
from typing import Annotated

from pydantic import Field

from actant import tool


@tool
async def weather(
    city: Annotated[str, Field(description="City to check")],
    days: int = 1,
) -> dict[str, object]:
    """Get a weather forecast."""
    return {"city": city, "days": days, "forecast": "sunny"}
```

Actant uses the function name, docstring, annotations, defaults, and Pydantic
field metadata to build the model-facing JSON schema. Arguments are validated
before execution. Async functions are awaited; sync functions run in a worker
thread so they do not block the activity event loop.

Native return values are wrapped in `ToolResult.ok(...)`. Return an explicit
`ToolResult` when you need an error, metadata, or content blocks.

```python
from actant.tools import ToolResult


@tool
async def load_report(report_id: str) -> ToolResult:
    """Load a report."""
    if not report_id:
        return ToolResult.fail("report_id is required")
    return ToolResult.ok({"report_id": report_id}, source="warehouse")
```

Register tools on the agent:

```python
agent = AgentDefinition(
    id="assistant",
    name="Assistant",
    persona="...",
    llm=llm,
    tools=ToolRegistry([weather, load_report]),
    tool_allowlist={"weather", "load_report"},
)
```

## Approvals

Add an approval prompt using the function's parameter names:

```python
@tool(approval="Publish {title}?")
async def publish(title: str) -> dict[str, str]:
    """Publish an update."""
    return {"published": title}
```

The call enters the normal durable AWAIT_HUMAN state. The function has not executed
at that point. Resolve it through the thread handle:

```python
await thread.resolve(tool_call_id, approved=True)
```

Approval executes the function only when `approved=True`. Rejection produces a
failed tool result, releases the tool-group barrier, and lets the agent handle
that result normally. Template fields are checked against the function
signature when the tool is defined. Use doubled braces (`{{` and `}}`) for
literal braces.

For policy that cannot be expressed as a template, `approval` may instead be a
sync or async callback receiving the validated argument dictionary.

For custom admission, pass a callback returning `ToolDecision`:

```python
from actant.tools import ToolDecision


async def admit_publish(args):
    if args["title"] == "draft":
        return ToolDecision.deny("Drafts cannot be published")
    return ToolDecision.execute()


@tool(admission=admit_publish)
async def publish(title: str) -> dict[str, str]:
    """Publish an update."""
    return {"published": title}
```

Custom callbacks may also return `ToolDecision.await_human(...)`. Add a `resolve=`
callback when the external answer itself should produce the tool result. Use a
class-based tool when admission needs the full tool-call or turn context.

## Advanced declarative tools

Subclass `Tool` when a tool needs custom invocation
state, full admission context, or specialized resolution behavior:

```python
from actant.core import JSONObject
from actant.tools import Tool, BaseToolInvocation, CallContext
from actant.tools import ToolResult, make_tool_schema


class EchoInvocation(BaseToolInvocation[JSONObject, object]):
    async def execute(self) -> ToolResult:
        message = self.params.get("message")
        if not isinstance(message, str):
            return ToolResult.fail("message is required")
        return ToolResult.ok({"echo": message})


class EchoTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            "echo",
            make_tool_schema(
                "echo",
                "Echo a message.",
                parameters={"message": {"type": "string"}},
                required=["message"],
            ),
        )

    async def build(self, params: JSONObject, ctx: CallContext) -> EchoInvocation:
        return EchoInvocation(params)
```

## ToolResult

Return success with `ToolResult.ok(...)`:

```python
return ToolResult.ok({"rows": rows})
```

Return failure with `ToolResult.fail(...)`:

```python
return ToolResult.fail("file not found")
```

Use `metadata` for product-side details that should be persisted with the tool
result but are not the main output:

```python
return ToolResult.ok(
    {"summary": "created report"},
    artifact_id="artifact_123",
    mime_type="text/html",
)
```

Three metadata keys mean something to the runtime:

- `terminal=True` ends the run after this tool group, without another model
  turn. `FinishTool` sets it; a verifier tool can too.
- `deliverables=[...]` on a terminal result names workspace paths the runtime
  reads from the thread's sandbox and stores through the worker's
  `ArtifactSink`. The stored refs come back as `metadata["artifacts"]` and on
  `RunCompletion.artifacts`. A path that cannot be read fails the tool and
  drops `terminal`, so the model can correct it.
- `artifacts` is written by the runtime, never by a tool.

Use `content_blocks` when the tool result needs multimodal provider input. Blocks are the
typed models in `actant.infra.blocks` (`TextBlock`, `AssetBlock`, `InlineImageBlock`), validated when
stored and when read back:

```python
return ToolResult(
    output={"image_size_bytes": len(data)},
    content_blocks=[
        InlineImageBlock(source=Base64Source(media_type="image/png", data=encoded_png)),
    ],
)
```

Products may interpret metadata and content blocks to emit artifacts, render UI
previews, or feed future agent turns.

## Sandboxed tools

A tool that runs code should not run it on the worker. Declare a `Sandbox`
parameter and the runtime opens one sandbox per thread, from the backend the
agent definition names, and hands it in. The parameter never appears in the
schema.

```python
from actant.infra.sandbox import Sandbox, SandboxSpec
from actant.tools import tool


@tool
async def run_script(path: str, sandbox: Sandbox) -> dict:
    """Run a Python file in the workspace."""
    result = await sandbox.exec(["python", path], timeout=120)
    return {"returncode": result.returncode, "stdout": result.stdout[-4000:]}


agent = AgentDefinition(
    ...,
    sandbox=SandboxSpec(backend="local", mount="/srv/agent-workspaces"),
    completion="terminal",
)
```

`Sandbox` is a filesystem plus `exec`: `read`, `write` (whole file), `ls`,
`exec(argv, cwd=, timeout=, env=)`, `close`. Paths are relative to the
thread's root. A class-based tool sets `needs_sandbox = True` and reads
`ctx.sandbox` in `build`. A `CallContext` parameter alone gives a tool its
agent, thread, run and call ids without a sandbox. `ctx.parent_thread_id` is
set when the calling thread is a subagent; `task` refuses to spawn from
one, so delegation is one level deep.

### Per-agent write access

Agents that share one sandbox can each be held to their own files. Declare what an
agent owns on its definition and pass it to `exec`:

```python
from actant.infra.sandbox import SandboxAccess

agent = AgentDefinition(
    ...,
    sandbox_access=SandboxAccess(
        user=SandboxAccess.user_for("kitchen-planner"),
        writable=["areas/kitchen", "notes/kitchen.md"],
    ),
)

# in a tool that declared the sandbox and takes a CallContext
await ctx.sandbox.exec(["bash", "-lc", command], timeout=120, access=ctx.sandbox_access)
```

When one definition runs many threads that each own a folder, give each thread its own
access when starting it; it is recorded on the thread, so restarts and replays keep it,
and takes the place of the definition's (which stays the default):

```python
await runtime.spawn(
    "author",
    "author-chair-1",
    brief,
    sandbox_access=SandboxAccess(
        user=SandboxAccess.user_for("author-chair-1"), writable=["objects/chair-1"]
    ),
)
```

`send_message(..., sandbox_access=...)` does the same on a thread's first contact.

The command runs as the agent's own Unix user (`runuser`), made once per sandbox. The
first such call makes the workspace root's and read-only to agents, once; an agent's first
call chowns its `writable` paths (relative to the workspace root) to it. Setup is
serialized per sandbox, the commands themselves never are, and once an agent owns all its
paths later calls skip setup entirely; a path that did not exist yet is chowned on the
first call after it appears. A process running as root that writes inside an agent's writable paths must preserve the file's owner (e.g. chown to the previous owner after an atomic replace); actant does not re-chown on every call. A write anywhere else fails with
`Permission denied` in stderr. Reads stay
open, and `scratch=True` (the default) gives it a private `/tmp/actant-<user>` as `HOME`
and `TMPDIR`. `exec` without `access` is unchanged.

Enforcing needs root, `useradd` and `runuser` where commands run, and a disk that keeps
owners. The `local` backend runs as
the developer, so there it logs a warning once and runs the command unenforced, as it
ignores `image` and `gpu`; run as root (a container) it enforces like Modal.

Backends: `local` (a directory under `mount`, subprocesses; explicitly
registered) and `modal` (`actant[modal]`: a `modal.Sandbox` on the container's own
disk). Register providers on the worker:

```python
from actant.infra.sandbox.registry import SandboxRegistry

runtime = AgentRuntime(
    client=client,
    stores=stores,
    resolve_agent=resolve_agent,
    sandboxes=SandboxRegistry(
        {"modal": ModalSandboxProvider("my-app", bucket="agents", secret_name="r2")},
        stores.sandboxes,
    ),
    artifact_sink=my_sink,
)
```

A sandbox has an id its owner picks, an opaque string. A thread's own sandbox
has the thread's id; the registry records each sandbox's backend id and spec in
`stores.sandboxes`, so another worker reattaches rather than opening a second
one over the same files. A product that owns a sandbox itself opens it under an
id of its own (`await registry.open("scan_42", spec)`), closes it when it is
done (`registry.close("scan_42")`), and anything else working in it attaches
(`registry.attach("scan_42")`) and never closes it; a thread works in it when
started with `ThreadInput(sandbox_id="scan_42")`. An exec's `timeout` must stay
under the ten-minute tool activity. Mounted buckets write whole files only
(no append, no seek), which is what `write` promises anyway.

`scrub_env` names variables (service keys from `secrets`) that `exec` removes
from the agent's own commands. It is best effort, not a security boundary.

## File tools

`actant.tools.files` has the tools an agent reads and edits its sandbox's files with. A model
edits best in the format it knows, so its client names one (`LLMClient.edit_format`), which is
also the tool's name, for the prompt:

```python
from actant.tools.files import file_tools

agent = AgentDefinition(
    ...,
    llm=llm,
    persona=PROMPT.format(edit=llm.edit_format),  # "Change your script with {edit}."
    tools=ToolRegistry([*file_tools(llm), *others]),
    sandbox=SandboxSpec(...),
)
```

| Tool | Given to | What it takes |
|---|---|---|
| `read_file` | every model | a path and a range of lines; at most 40,000 bytes, a picture as a picture |
| `apply_patch` | OpenAI | a patch: files added, updated, deleted |
| `edit_files` | Anthropic, Gemini | a list of `replace` and `write` changes |

An edit's changes are made in order, all or none. Paths are relative to the sandbox's root, or to
the first folder of the agent's `sandbox_access`, and may not leave it. The sandbox's `python`
needs `actant`, and Pillow to show a picture. An app's own tool writes a file as the agent with
`write(sandbox, ctx, path, data)`.

Use `file_tools(llm)` when an edit is only an edit: each call starts a command in the sandbox,
as the agent's own user. Use `apply` in a [service](#services-and-tools) when the app builds or
checks after an edit. That runs as the service's user, so nothing but `at`, its second argument,
keeps the agent to its own files: it says where a path is, and raises `Refused` for one the agent
may not write.

```python
import subprocess
import sys
from pathlib import Path
from threading import Lock

from actant.infra.sandbox.host import script_env
from actant.infra.sandbox.protocol import CallResponse
from actant.tools.files import Refused, Replace, Write, apply, within


class Script:
    def __init__(self) -> None:
        self.at = within(Path.cwd())
        self.editing = Lock()  # calls run at once: one's undo must not take back another's edit

    def edit_files(self, changes: list[Replace | Write]) -> CallResponse:
        """Edit your files, then run main.py. An edit that leaves it failing is not kept."""
        with self.editing:
            try:
                edited = apply(changes, self.at)
            except Refused as error:
                return CallResponse(error=str(error))
            command = [sys.executable, "main.py"]
            done = subprocess.run(command, capture_output=True, text=True, env=script_env())
            if done.returncode != 0:
                edited.undo()
                return CallResponse(error=f"not applied: {done.stderr[-2000:]}")
            return CallResponse(text=edited.text())
```

A tool for patches is the same with `apply(parse(patch), self.at)`; `parse` raises `Refused` too.
Return a refusal as a `CallResponse` with an `error`: one that is raised reaches the model with a
traceback, as any exception does.

## Services and tools

A service is a class served next to the sandbox's files; `tools()` exposes a
service to a model. Orchestration code calls services directly through a runner.

Write a service when tools share state or work on many files. Its public
methods are callable; as tools, the schema comes from each signature without
`self`, the description from the docstring. `open` (an optional classmethod)
and `close` are lifecycle, not callable. A plain `def` runs in a
worker thread. An `async def` runs on the host's event loop: blocking or
CPU-heavy work inside one stalls every other call until it awaits, so write
such a method as a plain `def` (or call `asyncio.to_thread` yourself).

```python
from dataclasses import dataclass, field

from actant.infra.sandbox import LocalRunner, SandboxRunner
from actant.tools import tools


@dataclass
class Page:
    text: str
    images: list[str | bytes] = field(default_factory=list)


class Notebook:
    @classmethod
    async def open(cls, title: str) -> "Notebook":
        return cls(title)

    def __init__(self, title: str) -> None:
        self.title = title
        self.lines: list[str] = []

    async def append(self, line: str) -> str:
        """Add a line to the notebook."""
        self.lines.append(line)
        return f"{len(self.lines)} lines"

    async def sketch(self, path: str) -> Page:
        """Return a saved drawing."""
        return Page("the sketch", [path])


# In-process: the same tools, run on an instance you hold.
local_tools = tools(Notebook, LocalRunner(Notebook("scratch")))

# In the thread's sandbox: the spec names the class, the host serves it there.
agent = AgentDefinition(
    ...,
    tools=ToolRegistry(tools(Notebook, SandboxRunner("notebook", init={"title": "scratch"}))),
    sandbox=SandboxSpec(
        backend="modal",
        services={
            "notebook": "myproduct.notebook:Notebook",
            # Calls the product makes itself, kept off the model's tool list.
            "pipeline": "myproduct.notebook:Pipeline",
        },
    ),
)
```

A method returns a `str`, an object with `.text` and `.images` (image file
paths or bytes, sent as image content blocks), or any JSON value. A
`CallResponse(error=...)` is a failed result with that text; an exception is one with
the traceback tail. Arguments are validated
against the signature, so a parameter typed as a pydantic model arrives as
that model. `RemoteRunner(endpoint, service, key, init)` calls a host you
reach yourself, and `call_host(endpoint, service, method, args, key=...)`
makes one call (with `await sandbox.endpoint()`). Every runner returns the same
`CallResponse` (`text`, `images`, `error`, `terminal`); `tools()` turns it into a
`ToolResult`. From orchestration code, call a runner directly:
```python
async with SandboxRunner("pipeline") as runner:
    result = await runner.call("stage", {}, key=thread_id, sandbox=sandbox)
```

`RemoteRunner` and `SandboxRunner` reuse asynchronous HTTP connection pools;
use an async context manager, or call `await runner.close()` when their owning
worker or stage ends. HTTP calls have a total deadline, not only a socket-idle
timeout. A transport failure reports that the call may have executed and is
never automatically retried; only a rejected sandbox credential is refreshed.

A sandbox serves several named services from one host (`python -m
actant.infra.sandbox.entry '{"services": {"name": "pkg.mod:Class"}}'`, an
`actant.infra.sandbox.protocol.HostConfig`). Give the model its
tools on one class and put the product's own calls on another, instead of
filtering methods. The host keeps one instance per service and thread and runs
calls concurrently. Services do not share instances: two classes over the same
state build it from the same `init` (the sandbox's files, or an object their
`open` looks up). Inside it, tools that
start scripts should pass `env=actant.infra.sandbox.host.script_env()` so the
scripts do not inherit `scrub_env`. On Modal the host is the sandbox
entrypoint, readiness is a TCP probe on `service_port`, and requests go through a
Modal connect token (cached, re-minted on a 401), so no port is public.
Connections are kept alive and pooled, so a call costs one round trip.
`Sandbox.close` asks the host to shut down: it calls each instance's `close`
and exits (SIGTERM, SIGINT and SIGHUP do
the same). Modal's `terminate`, `timeout` and `idle_timeout` kill the container
outright, so `close` does not run on those paths. The image needs actant and
the services' package installed.

A sandbox has no bucket and no key: its files are gone with it, and the app moves what it keeps over
links it signs. Serve `actant.infra.sandbox.files:Files`, name the storage host in
`SandboxSpec.hosts` (the only one it can then reach), and call:

| Method | Does |
| --- | --- |
| `listing(exclude, paths)` | The path, size and SHA-256 of every file, or of those at `paths`, less what the `exclude` patterns match; a file is read again only once written |
| `upload(files)` | Sends files to their links, large ones in parts, and returns the ETags |
| `download(files)` | Puts files in place, each checked against its digest first |
| `show(folder, files, ahead)` | Has a folder's files there to be read. Here that is to download them |
| `remember(folder)`, `recall(folder)` | Leaves a folder's digests in it before a snapshot, and takes them after a restore, so nothing is read again |

To open a large folder without downloading it, set `SandboxSpec.vm`, serve
`actant.infra.sandbox.lazy:LazyFiles` in place of `Files`, and call `show`. Every file is there at
once with its name and size, and is downloaded whole by the first to open it. Files that match
`ahead` are fetched in the background from the start: name what is always read, since a program
that opens files one after another waits for each. What is written goes to the sandbox's own disk,
and `listing` and `upload` work as they do on any folder; nothing unchanged is read for them. The
links must last as long as the sandbox. Its image needs `fuse3` and actant's `lazy` extra.

`Sandbox.snapshot(path)` keeps a folder with the backend and returns an id; `Sandbox.restore(path,
id)` puts it in any sandbox as that one's own copy. On Modal it is mounted, so a large folder opens
at once. Modal drops a snapshot after 30 days and `restore` then raises `KeyError`: keep the files
in storage too.

A `SandboxKeeper` given to `SandboxRegistry(keepers={backend: ...})` puts the files back when a
sandbox opens and keeps them before it closes. `SandboxRegistry.live` is one that is running, for
keeping them in between.

A file written between `listing` and the end of `upload` raises `Changed`: list again.

An input too large to copy (thousands of frames) can be mounted: set the spec's `mounts` to
`Mount(source, path)` entries, with `source` a `Location(bucket, prefix)`. Each is a read-only
`CloudBucketMount` at `DISK_PATH/<path>` (never the root), with the provider's endpoint and
bucket secret; files are fetched as they are read. Mounts may not overlap:

```python
from actant.infra.sandbox.base import Location, Mount

spec = SandboxSpec(
    backend="modal",
    mounts=(Mount(Location("agents", "captures/c1/"), "capture"),),
)
```

## Durable images

A sandbox and the worker that drives it keep separate storage, so images cross the boundary only
as bytes (`InlineSource`). The worker stores each one in its own `AssetStore`
(`AgentRuntime(asset_store=...)`, reaching tools as `CallContext.asset_store`) inside the tool
call, under `<thread_id>/images/<sha256><ext>` (the same bytes once), and the result carries
`AssetBlock(storage_key=..., mime=...)`; bytes never reach Temporal. Without a store, images stay
inline. One response's images may total `max_image_bytes` (`tools(cls, runner,
max_image_bytes=...)`, default 16 MiB); a larger one fails the call. Direct runner callers use
`to_tool_result(response, thread_id=..., store=...)`. `actant.infra.storage.s3.S3AssetStore` writes
under the same bucket and prefix an `S3AssetResolver` reads; the prefix must not expire.

The host never signs URLs. Resolve references when preparing a model request or displaying an
image. `AgentRuntime(assets=...)` accepts an `AssetResolver`. Direct runner callers can use the
same resolver. History never stores a URL.

`actant.infra.storage.s3.S3AssetResolver` takes a boto3-compatible client with bounded SDK timeouts,
used to check existence, plus the public endpoint and static `SigningKeys`. It restricts references to its bucket/prefix and signs each URL at the start of a fixed window,
so every process and restart sends the byte-identical URL for an image within that window and
the provider's prompt cache keeps matching. It reports explicit missing-object errors as
`MissingAsset`. Permission and transport failures propagate. Existence is checked once per key
per window in each resolver: later turns in the window sign the key with no request, and a
missing key is checked again each time. Applications own per-user access checks and retention,
and retention must not delete a referenced object inside a window; Actant does not infer object
lifetime from URL expiry.

For a provider that cannot fetch URLs (some gateways time out on presigned URLs), wrap the
resolver in `actant.infra.assets.InlineImages` (`actant[images]`): each picture is read from its URL
and sent inline, fitted to `image_side` and `image_bytes`, and kept in a byte-bounded LRU
(`cache_bytes`) so a thread's history is not re-read every turn. OpenAI direct keeps the URLs.

See [migration guide](migration-core.md) for wiring and legacy-image behavior.

## Finishing a task

A chat agent is done when it answers. A task agent has to say so. Give it
`FinishTool` and `completion="terminal"`: the run completes only on a
terminal result; a turn with no tool calls gets one reminder, a second ends
the run as exhausted with the stop reason stored on the run. `finish(summary,
paths=[...])` names the deliverables, which the runtime stores as artifacts.

## Advanced admission: Allow, Block, Wait

Most tools do not need admission logic. If a tool must ask for approval or wait
for an external condition, implement `can_execute`.

```python
from actant.tools import ToolDecision, ToolWaitRequest


class PublishTool(Tool):
    async def can_execute(self, call, invocation, context):
        if content_policy.blocks(call.args):
            return ToolDecision.deny("content policy blocked this action")

        if not await approval_store.is_approved(call.id):
            return ToolDecision.await_human(
                ToolWaitRequest(
                    kind="publish_approval",
                    prompt="Approve publishing this update?",
                    payload={"tool_call_id": call.id, "args": call.args},
                )
            )

        return ToolDecision.execute()
```

Admission decisions:

- `allow`: execute immediately
- `block`: mark the call blocked with a reason
- `wait`: mark the call waiting and let the product resolve it later

The product resolves waiting calls through its own API/service flow and then
wakes the runtime.

## Product-Owned Side Effects

Tools can touch external systems, but keep side effects explicit and auditable.

Recommended patterns:

- validate input inside `execute`
- return structured output, not only strings
- write large files to product storage and return artifact references
- include enough metadata for UI and later inspection
- make destructive tools use admission
- make long-running remote work resumable where possible

Avoid:

- hiding critical state only in model text
- returning huge payloads that should be artifacts
- doing app authorization inside the model prompt instead of the product API
- writing duplicate conversation messages from inside tools

## Deferred resolution

If a tool waits, the product resolves it through the runtime facade:

```python
thread = runtime.thread(agent_id, thread_id)
await thread.resolve(tool_call_id, approved=True, answer="Approved")
```

Do not update tool-call rows yourself or continue the model inline from the
approval endpoint. `resolve_tool_call` signals the workflow, which persists the
resolution and releases the durable tool-group barrier, allowing the existing
workflow to resume normally.
See [pauses and deferred work](pauses-and-resume.md) for details.

## Testing Tools

Unit-test a function tool directly:

```python
invocation = await weather.build({"city": "Paris", "days": 2}, ctx)
result = await invocation.execute()
assert result.output["city"] == "Paris"
```

Integration-test through `AgentRuntime` when you need to verify:

- schema exposure
- tool-call persistence
- admission behavior
- waiting/resolution
- continuation after tool results

Use fake LLM providers for deterministic tool calls and outputs.
