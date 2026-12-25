"""The service host: serves named service classes over HTTP from inside a sandbox.

A service is a plain class whose public methods are callable remotely (see
:mod:`actant.infra.sandbox.service`). Running its methods next to the sandbox's files
keeps file-heavy work and in-memory state out of the worker; only text and
image bytes cross the boundary.

::

    python -m actant.infra.sandbox.entry \
        '{"host": {"services": {"tools": "pkg.mod:Tools", "stages": "pkg.mod:Stages"}}}'

(:mod:`actant.infra.sandbox.entry` is the command line; this module is imported, never
run as ``__main__``, so :func:`script_env` sees the configuration ``main`` set.)

Services are fixed at launch. Requests name a service and a method, never a module.
Several services let a product keep the model's tools on one class and the calls
its own code makes (setup, stages, checks) on another, without filtering.

Protocol (JSON bodies, typed in :mod:`actant.infra.sandbox.protocol`)::

    POST /v1/call CallRequest -> CallResponse
    POST /v1/cancel CancelRequest -> stop that call (its method sees CancelledError)
    POST /v1/shutdown         -> close instances, push, exit

Connections are kept alive (HTTP/1.1); :func:`post` is the pooled client.

One instance per ``(service, key)``, created on its first call with ``init``
(``await Class.open(**init)`` when the class defines ``open``, else
``Class(**init)``); later calls with that key reuse it and ignore ``init``.
Services do not share instances: two classes that work on the same state build it
from the same ``init`` (the sandbox's files, or an object their ``open`` looks up).
Arguments are validated against the method's signature before the call, so a
parameter annotated with a pydantic model or a ``Literal`` receives that type.
Calls run concurrently, each once per ``CallRequest.call_id``: a request under an id the
host is running or has finished (within ``KEEP_FINISHED_S``) waits for that run and gets
its result (a caller whose worker was lost sends its call again and gets the one result);
a request under a cancelled id answers cancelled without running; a different request
under a known id is refused with 409. When ``ACTANT_HOST_TOKEN`` is set at launch, every call
needs ``Authorization: Bearer <token>`` (checked before the body is read); the
variable is removed from the process environment once read.

Storage pushes (``HostConfig.push``) never fail or stall a call. A push runs after
calls and every ``interval_s`` while calls have completed since the last successful
one; never two at once. Each is killed (its process group) after ``timeout_s``. A
host that pushes adds a :class:`~actant.infra.sandbox.protocol.StorageStatus` to every
call response (``CallResponse.storage``).

Returned images go back as bytes (``InlineSource``); the worker stores them in its own
storage. The host never writes them to a bucket.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import functools
import hmac
import importlib
import inspect
import json
import mimetypes
import os
import select
import signal
import socket
import sys
import threading
import time
import traceback
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit


from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from actant.infra.logs import log_to_stderr
from actant.infra.sandbox.base import Endpoint
from actant.infra.sandbox.protocol import (
    CallRequest,
    CancelRequest,
    CallResponse,
    Header,
    HostConfig,
    Image,
    InlineSource,
    PushConfig,
    Route,
    ServiceConfig,
    StorageStatus,
)
from actant.infra.sandbox.command import run_command
from actant.infra.sandbox.processes import Workers

TOKEN_ENV = "ACTANT_HOST_TOKEN"
#: A pooled client connection idle longer than this is not reused: a proxy may have
#: dropped it, and a request lost on a half-closed connection cannot be told apart
#: from one that ran.
IDLE_REUSE_S = 20.0
MAX_IDLE_PER_HOST = 32
#: The instance lifecycle; never callable.
LIFECYCLE = frozenset({"open", "close"})
MAX_BODY = 256 * 1024 * 1024
#: A finished or cancelled call is kept this long, so the same call sent again (its worker
#: was lost, even after the result was written to it) gets that result and never runs
#: twice; at most this many are kept, the oldest dropped first.
KEEP_FINISHED_S = 600.0
MAX_FINISHED = 1024
#: How long a cancel waits for the cancelled method's cleanup before it answers.
CANCEL_GRACE_S = 2.0
_IMAGE_MAGIC = {
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
}

_scrub: frozenset[str] = frozenset()


def scrub(names: Iterable[str]) -> None:
    """Set the names :func:`script_env` removes, for this process."""
    global _scrub
    _scrub = frozenset(names)


def script_env() -> dict[str, str]:
    """This process's environment minus the host's ``HostConfig.scrub`` names.

    The host keeps every variable because methods call external APIs with them. Pass this
    as ``env=`` to any subprocess a tool starts for code it did not write. Best
    effort, not a security boundary.
    """
    return {name: value for name, value in os.environ.items() if name not in _scrub}


def service_methods(cls: type) -> list[str]:
    """The service's callable methods: public functions (``async def`` or plain ``def``) on the class
    and its bases, in definition order, excluding :data:`LIFECYCLE`. Static and class
    methods and properties are not callable."""
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        for name in vars(klass):
            if name not in names:
                names.append(name)
    return [
        name
        for name in names
        if not name.startswith("_")
        and name not in LIFECYCLE
        and inspect.isfunction(inspect.getattr_static(cls, name))
    ]


@functools.cache
def parameters_model(cls: type, method: str) -> type[BaseModel]:
    """The pydantic model of ``cls.method``'s parameters, without ``self``.

    Annotations are resolved one parameter at a time, so a return annotation that
    only exists for type checkers does not matter.
    """
    function = inspect.getattr_static(cls, method)
    parameters = list(inspect.signature(function).parameters.values())[1:]  # ``self``
    fields: dict[str, tuple[object, object]] = {}
    for parameter in parameters:
        if parameter.kind in {
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            raise TypeError(f"{cls.__name__}.{method} must use named parameters only")
        annotation = parameter.annotation
        if annotation is inspect.Parameter.empty:
            raise TypeError(f"{cls.__name__}.{method}: parameter {parameter.name!r} needs a type")
        if isinstance(annotation, str):
            # ``from __future__ import annotations``: resolve in the method's module.
            annotation = eval(annotation, function.__globals__, {cls.__name__: cls})  # noqa: S307
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[parameter.name] = (annotation, default)
    return create_model(  # pyright: ignore[reportCallIssue, reportArgumentType]
        f"{cls.__name__}{method.title().replace('_', '')}Params",
        __config__=ConfigDict(extra="forbid"),
        **fields,  # pyright: ignore[reportArgumentType]
    )


def image_type(data: bytes) -> str | None:
    """The media type of PNG, JPEG, GIF or WebP bytes; ``None`` for anything else."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((kind for magic, kind in _IMAGE_MAGIC.items() if data.startswith(magic)), None)


def load(path: str) -> type:
    """``"pkg.mod:Class"`` to the class."""
    module_name, _, qualname = path.partition(":")
    target: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    if not isinstance(target, type):
        raise TypeError(f"{path} is not a class")
    return target


def encode_output(output: object) -> CallResponse:
    """A service method's return value as a response.

    ``str`` is the text. An object with ``.text`` and ``.images`` carries images as
    file paths or bytes, each optionally an ``(image, caption)`` pair; a path must name
    an image file (by extension) and bytes must be one (by magic number), because a
    path can be model-steered and anything else would leave the sandbox or be rejected
    by the LLM. Such an object with a true ``.terminal`` ends the agent's run
    (``CallResponse.terminal``). Other values are JSON-encoded.
    """
    if isinstance(output, CallResponse):  # another host's answer, passed on
        terminal = output.terminal and output.error is None
        return output.model_copy(update={"terminal": terminal, "storage": None})
    if isinstance(output, str):
        return CallResponse(text=output)
    if hasattr(output, "text") and hasattr(output, "images"):
        text = str(output.text)  # pyright: ignore[reportAttributeAccessIssue]
        images: list[Image] = []
        for index, entry in enumerate(output.images):  # pyright: ignore[reportAttributeAccessIssue]
            image, caption = entry if isinstance(entry, tuple) else (entry, None)
            if isinstance(image, bytes | bytearray):
                name, data = f"image-{index}", bytes(image)
                media_type = image_type(data) or ""
                if not media_type:
                    text += f"\n(dropped {name}: not PNG, JPEG, GIF or WebP bytes)"
                    continue
            else:
                name = str(image)
                media_type = mimetypes.guess_type(name)[0] or ""
                if not media_type.startswith("image/"):
                    text += f"\n(dropped {name}: not an image file)"
                    continue
                data = Path(name).read_bytes()
            source = InlineSource(data_b64=base64.b64encode(data).decode())
            images.append(Image(name=name, media_type=media_type, source=source, caption=caption))
        terminal = bool(getattr(output, "terminal", False))
        return CallResponse(text=text, images=images, terminal=terminal)
    if isinstance(output, BaseModel):
        return CallResponse(text=output.model_dump_json())
    try:
        return CallResponse(text=json.dumps(output, default=str))
    except (TypeError, ValueError):
        return CallResponse(text=str(output))


def failure(error: BaseException) -> CallResponse:
    """An exception as a response the model can correct from; the tail keeps it short."""
    tail = "".join(traceback.format_exception(error)[-3:])
    return CallResponse(error=f"{type(error).__name__}: {error}\n{tail}")


#: The service the host call running in this context serves (``"tools"``), set around each
#: call and inherited by what it starts (tasks, ``asyncio.to_thread``): what a service's shared
#: resources (a pool, a gate) can order their waiting work by. ``None`` outside a host call.
_CALL_SERVICE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "actant_call_service", default=None
)


def current_service() -> str | None:
    """The service the host call running here serves, or ``None`` outside one."""
    return _CALL_SERVICE.get()


async def call_method(
    instance: object, method: str, args: Mapping[str, object], *, finish_threads: bool = False
) -> CallResponse:
    """Validate the arguments, run one service method, and encode its result or its exception.

    A plain ``def`` runs in a worker thread, so it never stalls other calls. An
    ``async def`` runs on the event loop: CPU-heavy or blocking work inside one
    stalls every concurrent call until it awaits, so such a method should be a
    plain ``def`` or hand the work to ``asyncio.to_thread`` itself.

    A thread cannot be interrupted: with ``finish_threads`` a cancelled call ends when its
    method does, so what owns the instance knows when nothing uses it any more.
    """
    try:
        params = parameters_model(type(instance), method).model_validate(args)
        kwargs = {name: getattr(params, name) for name in type(params).model_fields}
        function = getattr(instance, method)
        if inspect.iscoroutinefunction(function):
            output = await function(**kwargs)
        else:
            running = asyncio.ensure_future(asyncio.to_thread(function, **kwargs))
            output = await (_to_its_end(running) if finish_threads else running)
        return encode_output(await _maybe_await(output))
    except Exception as error:  # noqa: BLE001 -- a method failure is a result, not a crash
        return failure(error)


async def _to_its_end(running: asyncio.Future[object]) -> object:
    """``running``'s result. A cancelled caller waits for it to end, then is cancelled."""
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        await asyncio.wait([running])
        raise


async def _maybe_await(value: object) -> object:
    return await value if inspect.isawaitable(value) else value


async def open_instance(cls: type, init: Mapping[str, object]) -> object:
    opener = getattr(cls, "open", None)
    return await _maybe_await(opener(**init)) if opener is not None else cls(**init)


async def run_bounded(
    argv: list[str], timeout: float, *, stdin: bytes | None = None, capture: bool = False
) -> tuple[str | None, bytes]:
    """Run ``argv`` (its process group killed after ``timeout``); its short failure reason
    (``None`` when it exited 0) and, with ``capture``, its stdout."""
    try:
        # A push lists every file it uploads: not worth holding.
        done = await run_command(argv, timeout=timeout, stdin=stdin, capture=capture)
    except OSError as error:
        return f"could not start: {error}"[:500], b""
    if done.returncode is None:
        return f"timed out after {timeout:g}s", b""
    if done.returncode:
        tail = done.stderr.decode(errors="replace").strip()[-500:]
        return f"exited {done.returncode}: {tail}", done.stdout
    return None, done.stdout


_idle: dict[tuple[str, str], list[tuple[HTTPConnection, float]]] = {}
_idle_lock = threading.Lock()


def _prune() -> None:
    """Close stale idle connections to every host, so closed sandboxes leave no sockets."""
    now = time.monotonic()
    for slot, pool in list(_idle.items()):
        for connection, since in pool:
            if now - since >= IDLE_REUSE_S:
                connection.close()
        pool[:] = [(c, since) for c, since in pool if now - since < IDLE_REUSE_S]
        if not pool:
            del _idle[slot]


def _take_idle(slot: tuple[str, str]) -> HTTPConnection | None:
    """A pooled connection to use again. One that is readable was closed by the server, or
    was sent something unasked: it is dropped."""
    with _idle_lock:
        _prune()
        pool = _idle.get(slot, [])
        while pool:
            connection, _ = pool.pop()
            if connection.sock is not None and not select.select([connection.sock], [], [], 0)[0]:
                return connection
            connection.close()
    return None


def _keep_idle(slot: tuple[str, str], connection: HTTPConnection) -> None:
    with _idle_lock:
        pool = _idle.setdefault(slot, [])
        if len(pool) < MAX_IDLE_PER_HOST:
            pool.append((connection, time.monotonic()))
            return
    connection.close()


def post(endpoint: Endpoint, path: str, body: bytes, timeout: float) -> tuple[int, bytes]:
    """``POST`` to a host over a pooled keep-alive connection. Blocking: run it in a thread.

    Never sends a call twice. A reused connection that fails while the request is written
    left the server with part of one, which it does not run, so the request goes once more
    on a new connection. Any later failure raises ``OSError``: the call may have run.
    """
    url = urlsplit(endpoint.url)
    slot = (url.scheme, url.netloc)
    headers = {Header.CONTENT_TYPE: "application/json", **endpoint.headers}
    target = url.path.rstrip("/") + path
    connection = _take_idle(slot)
    if connection is not None:
        assert connection.sock is not None
        connection.sock.settimeout(timeout)
        try:
            connection.request("POST", target, body, headers)
        except OSError:
            connection.close()
            connection = None
    try:
        if connection is None:
            factory = HTTPSConnection if url.scheme == "https" else HTTPConnection
            connection = factory(url.netloc, timeout=timeout)
            connection.request("POST", target, body, headers)
        reply = connection.getresponse()
        data = reply.read()
    except BaseException:
        if connection is not None:
            connection.close()
        raise
    if reply.will_close:
        connection.close()
    else:
        _keep_idle(slot, connection)
    return reply.status, data


@dataclass
class _Call:
    """One call id's run: the request that started it, and its task. A call cancelled
    before it arrived has no request and a cancelled task."""

    request: CallRequest | None
    task: asyncio.Future[CallResponse]
    #: ``time.monotonic()`` when the task finished.
    finished: float | None = None

    def finish(self, _: object) -> None:
        self.finished = time.monotonic()

    def stop(self) -> None:
        """Cancel the task once: a second cancel would cut short the method's cleanup."""
        if isinstance(self.task, asyncio.Task) and not self.task.cancelling():
            self.task.cancel()


class Host:
    def __init__(
        self,
        services: Mapping[str, type],
        *,
        placed: Mapping[str, ServiceConfig] | None = None,
        token: str | None = None,
        push: PushConfig | None = None,
    ) -> None:
        self.services = dict(services)
        self.methods = {name: frozenset(service_methods(cls)) for name, cls in services.items()}
        self.workers = {
            name: Workers(name, config, _scrub)
            for name, config in (placed or {}).items()
            if config.processes
        }
        self.token = token
        self.push = push
        # Futures, not instances: two parallel first calls share one ``open``.
        self.instances: dict[tuple[str, str], asyncio.Future[object]] = {}
        self._push_due = asyncio.Event()
        self._push_lock = asyncio.Lock()
        self._pending = False
        self._last_attempt: float | None = None
        self._last_success: float | None = None
        self._last_error: str | None = None
        self._failures = 0
        self._shutdown: asyncio.Future[None] | None = None
        self.stop = asyncio.Event()
        self.writers: set[asyncio.StreamWriter] = set()
        #: Running, finished and cancelled calls, by call id (``KEEP_FINISHED_S``).
        self.calls: dict[str, _Call] = {}

    async def instance(self, service: str, key: str, init: Mapping[str, object]) -> object:
        slot = (service, key)
        future = self.instances.get(slot)
        if future is None:
            opening = open_instance(self.services[service], init)
            future = self.instances[slot] = asyncio.ensure_future(opening)

            def opened(done: asyncio.Future[object]) -> None:
                if done.cancelled() or done.exception() is not None:
                    del self.instances[slot]  # the next call opens it again

            future.add_done_callback(opened)
        # Shielded: a cancelled caller leaves the ``open`` it shares with others running.
        return await asyncio.shield(future)

    async def call(self, request: CallRequest) -> tuple[HTTPStatus, CallResponse]:
        if request.service not in self.services:
            return HTTPStatus.NOT_FOUND, CallResponse(
                error=f"unknown service {request.service!r}; served: {sorted(self.services)}"
            )
        if request.method not in self.methods[request.service]:
            return HTTPStatus.NOT_FOUND, CallResponse(
                error=f"unknown service method {request.method!r}"
            )
        entry = self.calls.get(request.call_id)
        if entry is None and self._shutdown is not None:
            return HTTPStatus.SERVICE_UNAVAILABLE, CallResponse(error="service host is closing")
        if entry is None:
            self._forget_finished()
            entry = _Call(request, asyncio.create_task(self._run(request)))
            entry.task.add_done_callback(entry.finish)
            self.calls[request.call_id] = entry
        elif entry.request is not None and entry.request != request:
            return HTTPStatus.CONFLICT, CallResponse(
                error=f"call id {request.call_id!r} already names a different call"
            )
        # Shielded: a caller that goes away leaves the call running for a retry to attach.
        await asyncio.wait([entry.task])  # never cancels it
        if entry.task.cancelled():
            return HTTPStatus.OK, CallResponse(error="cancelled: its caller gave up on it")
        return HTTPStatus.OK, entry.task.result()

    async def cancel(self, call_id: str) -> CallResponse:
        """Stop ``call_id``: cancel its task, so an ``async def`` method sees
        ``CancelledError`` at its next await and its cleanup runs (a subprocess it waits on is
        killed by that cleanup). A plain ``def`` in a thread cannot be interrupted and
        finishes on its own. Waits at most ``CANCEL_GRACE_S`` for the task to end."""
        entry = self.calls.get(call_id)
        if entry is None:
            # Cancelled before it arrived: a delayed request for it must not run.
            self._forget_finished()
            tombstone: asyncio.Future[CallResponse] = asyncio.get_running_loop().create_future()
            tombstone.cancel()
            self.calls[call_id] = _Call(None, tombstone, finished=time.monotonic())
            return CallResponse(text="not running")
        if entry.task.done():
            return CallResponse(text="not running")
        entry.stop()
        done, _ = await asyncio.wait([entry.task], timeout=CANCEL_GRACE_S)
        return CallResponse(text="cancelled" if done else "cancelling")

    def _forget_finished(self) -> None:
        """Drop finished calls past ``KEEP_FINISHED_S``, then the oldest past
        ``MAX_FINISHED``. Running calls are never dropped."""
        finished = sorted(
            (entry.finished, call_id)
            for call_id, entry in self.calls.items()
            if entry.finished is not None
        )
        expired = time.monotonic() - KEEP_FINISHED_S
        excess = len(finished) - MAX_FINISHED
        for index, (at, call_id) in enumerate(finished):
            if at < expired or index < excess:
                del self.calls[call_id]

    async def _run(self, request: CallRequest) -> CallResponse:
        token = _CALL_SERVICE.set(request.service)
        try:
            workers = self.workers.get(request.service)
            payload = await workers.call(request) if workers is not None else None
            if payload is None:
                instance = await self.instance(request.service, request.key, request.init)
                payload = await call_method(
                    instance, request.method, request.args, finish_threads=True
                )
        except Exception as error:  # noqa: BLE001 -- ``open`` failed; report, keep serving
            payload = failure(error)
        finally:
            _CALL_SERVICE.reset(token)
            if self.push:  # a cancelled call may have written files too
                self._pending = True
                self._push_due.set()
        if self.push:
            payload = payload.model_copy(update={"storage": self.storage_status()})
        return payload

    def storage_status(self) -> StorageStatus:
        """The push status added to call responses."""
        return StorageStatus(
            last_attempt_at=self._last_attempt,
            last_success_at=self._last_success,
            last_error=self._last_error,
            consecutive_failures=self._failures,
            pending=self._pending,
        )

    async def pusher(self) -> None:
        """Push after calls (one running, at most one pending) and every
        ``push.interval_s`` while a completed call is not yet pushed."""
        assert self.push
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._push_due.wait(), self.push.interval_s)
            if self._push_due.is_set() or self._pending:
                self._push_due.clear()
                await self.push_now()

    async def push_now(self) -> None:
        """Run the push command once, bounded by ``push.timeout_s``. Never raises."""
        if not self.push:
            return
        async with self._push_lock:
            self._pending = False
            self._last_attempt = started = time.time()
            error = await self._run_push(self.push)
            if error is None:
                self._last_success, self._last_error, self._failures = started, None, 0
            else:
                # A call during the push set ``_pending`` again; a failure keeps it set.
                self._pending = True
                self._last_error, self._failures = error, self._failures + 1
                print(f"storage push failed: {error}", file=sys.stderr, flush=True)

    @staticmethod
    async def _run_push(push: PushConfig) -> str | None:
        """The push's short failure reason, or ``None`` when it exited 0."""
        return (await run_bounded(push.argv, push.timeout_s))[0]

    def reject(
        self, verb: str, path: str, headers: Mapping[str, str]
    ) -> tuple[HTTPStatus, CallResponse] | None:
        """Why a request is refused before its body is read, or ``None``.
        ``headers`` are keyed by lower-cased name."""
        if path not in set(Route):
            return HTTPStatus.NOT_FOUND, CallResponse(error=f"no route {verb} {path}")
        if verb != "POST":
            return HTTPStatus.METHOD_NOT_ALLOWED, CallResponse(error="use POST")
        if self.token is not None and not hmac.compare_digest(
            headers.get(Header.AUTHORIZATION.lower(), ""), f"Bearer {self.token}"
        ):
            return HTTPStatus.UNAUTHORIZED, CallResponse(error="bad or missing bearer token")
        if int(headers.get(Header.CONTENT_LENGTH.lower()) or 0) > MAX_BODY:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, CallResponse(error="body too large")
        return None

    async def route(self, body: bytes) -> tuple[HTTPStatus, CallResponse]:
        try:
            request = CallRequest.model_validate_json(body)
        except ValidationError as error:
            return HTTPStatus.BAD_REQUEST, CallResponse(error=f"bad call request: {error}")
        return await self.call(request)

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """HTTP/1.1 with keep-alive: requests on one connection are answered in turn."""
        self.writers.add(writer)
        try:
            await self._answer(reader, writer)
        except ConnectionError:
            pass
        finally:
            self.writers.discard(writer)
            writer.close()

    async def _answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        close = False
        while not close:
            head, refused = await _read_head(reader)
            if refused is not None:
                await respond(writer, HTTPStatus.BAD_REQUEST, CallResponse(error=refused))
            if head is None:
                return
            status, payload, close = await self.handle(head, reader)
            try:
                await respond(writer, status, payload, close=close)
            finally:  # after the reply, so the caller sees shutdown finish, if it is there
                if self._shutdown is not None and self._shutdown.done():
                    self.stop.set()

    async def handle(
        self, head: bytes, reader: asyncio.StreamReader
    ) -> tuple[HTTPStatus, CallResponse, bool]:
        """One request: its status, payload, and whether the connection must close."""
        try:
            lines = head.decode("latin-1").split("\r\n")
            verb, target, version = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                name, sep, value = line.partition(":")
                if sep:
                    headers[name.strip().lower()] = value.strip()
            connection = headers.get(Header.CONNECTION.lower(), "")
            close = version != "HTTP/1.1" or connection.lower() == "close"
            path = target.split("?")[0]
            refused = self.reject(verb, path, headers)
            if refused is not None:
                return *refused, True  # the body is unread: the connection is spent
            body = await reader.readexactly(int(headers.get(Header.CONTENT_LENGTH.lower()) or 0))
        except (ValueError, asyncio.IncompleteReadError) as error:
            bad = CallResponse(error=f"malformed request: {error}")
            return HTTPStatus.BAD_REQUEST, bad, True
        if path == Route.CANCEL:
            try:
                call_id = CancelRequest.model_validate_json(body).call_id
            except ValidationError as error:
                bad = CallResponse(error=f"bad cancel request: {error}")
                return HTTPStatus.BAD_REQUEST, bad, close
            return HTTPStatus.OK, await self.cancel(call_id), close
        if path == Route.SHUTDOWN:
            await self.shutdown()
            storage = self.storage_status() if self.push else None
            return HTTPStatus.OK, CallResponse(text="stopped", storage=storage), True
        return *(await self.route(body)), close

    async def close_instances(self) -> None:
        """Stop the calls and opens still running, then close the instances. What has not
        ended after :data:`CANCEL_GRACE_S` (a thread) is closed under: the push must run."""
        running = [entry for entry in self.calls.values() if not entry.task.done()]
        for entry in running:
            entry.stop()
        opening = [future for future in self.instances.values() if not future.done()]
        for future in opening:
            future.cancel()
        if running or opening:
            await asyncio.wait([*(e.task for e in running), *opening], timeout=CANCEL_GRACE_S)
        await asyncio.gather(*(workers.close() for workers in self.workers.values()))
        for future in list(self.instances.values()):
            if future.done() and not future.cancelled() and future.exception() is None:
                closer = getattr(future.result(), "close", None)
                if closer is not None:
                    with contextlib.suppress(Exception):
                        await _maybe_await(closer())

    def shutdown(self) -> asyncio.Future[None]:
        """Close instances and push storage once more. Runs once; :func:`serve` then exits.

        The push waits for one already running, so it ends within twice ``push.timeout_s``."""
        if self._shutdown is None:
            self._shutdown = asyncio.ensure_future(self._close_and_push())
        return self._shutdown

    async def _close_and_push(self) -> None:
        await self.close_instances()
        await self.push_now()


async def _read_head(reader: asyncio.StreamReader) -> tuple[bytes | None, str | None]:
    """The next request's head, or ``None`` with what was wrong, if it was not a clean close
    between requests."""
    try:
        return await reader.readuntil(b"\r\n\r\n"), None
    except asyncio.IncompleteReadError as error:
        return None, "truncated" if error.partial else None
    except asyncio.LimitOverrunError:
        return None, "head too large"


async def respond(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    payload: CallResponse,
    *,
    close: bool = True,
) -> None:
    data = payload.to_json()
    head = [
        f"HTTP/1.1 {status.value} {status.phrase}",
        f"{Header.CONTENT_TYPE}: application/json",
        f"{Header.CONTENT_LENGTH}: {len(data)}",
        *([f"{Header.CONNECTION}: close"] if close else []),
    ]
    writer.write(("\r\n".join(head) + "\r\n\r\n").encode() + data)
    await writer.drain()


async def settle_tasks() -> None:
    """Cancel the tasks a service left running and take their outcomes, before ``asyncio.run``
    would: one that fails as it is cancelled (a client closed under its request) then ends
    quietly instead of printing a traceback at exit. Bounded by :data:`CANCEL_GRACE_S`."""
    rest = asyncio.all_tasks() - {asyncio.current_task()}
    for task in rest:
        task.cancel()
    if rest:
        done, _ = await asyncio.wait(rest, timeout=CANCEL_GRACE_S)
        for task in done:
            if not task.cancelled():
                task.exception()


async def serve(host: Host, config: HostConfig) -> None:
    """Serve until SIGTERM, SIGINT, SIGHUP or ``POST /v1/shutdown``; on any exit, close
    the instances and push storage once more. Modal's ``terminate`` and timeouts send
    SIGKILL, which nothing can handle: close the sandbox through its handle instead."""
    server = await asyncio.start_server(host.connection, config.bind, config.port)
    if config.ready_fd is not None:
        with socket.socket(fileno=config.ready_fd) as ready:
            ready.sendall(str(server.sockets[0].getsockname()[1]).encode())
    pusher = asyncio.create_task(host.pusher()) if host.push else None
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(signum, host.stop.set)
    try:
        await host.stop.wait()
    finally:
        server.close()
        await host.shutdown()
        if pusher is not None:
            pusher.cancel()
        for writer in list(host.writers):
            writer.close()
        await settle_tasks()


def load_services(config: HostConfig) -> dict[str, type]:
    """``config``'s service classes, imported."""
    return {
        name: load(path if isinstance(path, str) else path.path)
        for name, path in config.services.items()
    }


def main(config: HostConfig, services: Mapping[str, type] | None = None) -> int:
    """Serve ``config`` (its ``services`` when already loaded) until stopped
    (:mod:`actant.infra.sandbox.entry` is the command line)."""
    log_to_stderr()
    scrub(config.scrub)
    services = load_services(config) if services is None else services
    token = os.environ.pop(TOKEN_ENV, None)
    placed = {n: s for n, s in config.services.items() if isinstance(s, ServiceConfig)}
    host = Host(services, placed=placed, token=token, push=config.push)
    asyncio.run(serve(host, config))
    return 0
