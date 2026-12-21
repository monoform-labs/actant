"""Services: a plain class whose public methods are callable remotely.

A product writes an ordinary class, with no actant import::

    class Notes:
        @classmethod
        async def open(cls, folder: str) -> "Notes": ...   # optional; else Notes(**init)

        async def add(self, title: str, body: str = "") -> str:
            \"\"\"Save a note.\"\"\"

Its methods are the public functions (``async def`` or plain ``def``) on the class
and its bases, minus ``open`` and ``close`` (:func:`actant.infra.sandbox.host.service_methods`).
A plain ``def`` runs in a worker thread; an ``async def`` runs on the host's event
loop, so blocking or CPU-heavy work in one stalls every concurrent call until it
awaits. Arguments are validated against the method's signature without ``self``
(:func:`actant.infra.sandbox.host.parameters_model`), so methods receive the annotated types.

A method returns ``str``, an object with ``.text`` and ``.images`` (file paths or
bytes, each optionally an ``(image, caption)`` pair; a true ``.terminal`` also ends
the agent's run), or any JSON-encodable value; every runner encodes it as the same
:class:`~actant.infra.sandbox.protocol.CallResponse`.

A :class:`Runner` says where the methods run: :class:`LocalRunner` in-process,
:class:`RemoteRunner` against a host endpoint, or :class:`SandboxRunner` against a
sandbox's host (a name in the spec's ``services``). Orchestration code calls a
runner directly; :func:`actant.tools.tools` exposes a service to a model through one.
"""

from __future__ import annotations

import asyncio
import contextlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from pydantic import ConfigDict, TypeAdapter

from actant.infra.json_values import decode_object

if TYPE_CHECKING:
    import httpx

import actant.infra.sandbox.host as host
from actant.infra.temporal import heartbeating
from actant.infra.sandbox.base import Endpoint, Sandbox
from actant.infra.sandbox.protocol import (
    CallRequest,
    CallResponse,
    CancelRequest,
    ResumeRequest,
    Route,
    VerifiedCall,
    wire_digest,
)

DEFAULT_CALL_TIMEOUT_S = 600.0
#: Concurrent connections one runner holds to service hosts. A call past the cap waits
#: for a free connection inside its own deadline.
MAX_HOST_CONNECTIONS = 64
#: How long a caller that gave up on a call waits for the host to take its cancel.
CANCEL_SEND_S = 5.0


_FIELDS = TypeAdapter(dict[str, object], config=ConfigDict(ser_json_inf_nan="constants"))


def _wire_fields(fields: Mapping[str, object]) -> dict[str, object]:
    """Snapshot service inputs and nested models before the first await."""
    return decode_object(_FIELDS.dump_json(dict(fields), warnings="error").decode())


class Runner(Protocol):
    """Runs one service method. ``needs_sandbox`` says :meth:`call` needs ``sandbox``;
    ``key`` names the host-side instance where the runner does not fix one. ``call_id``
    (``CallRequest.call_id``) identifies a call while retained on the host.
    ``None`` gives a fresh id. Only ``resume`` guarantees observation without dispatch."""

    needs_sandbox: bool

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
    ) -> CallResponse: ...


class LocalRunner:
    """Runs methods on an instance in this process."""

    needs_sandbox = False

    def __init__(self, instance: object) -> None:
        self.instance = instance

    def service_identity(self) -> str:
        cls = type(self.instance)
        return wire_digest([cls.__module__, cls.__qualname__])

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
        expected_arguments: str | None = None,
    ) -> CallResponse:
        del key, sandbox, call_id
        return await host.call_method(
            self.instance, method, args, expected_arguments=expected_arguments
        )


class _HostRunner(ABC):
    service: str
    init: dict[str, object]
    timeout: float

    def service_identity(self) -> str:
        return wire_digest([self.service, _wire_fields(self.init), self.timeout])

    @abstractmethod
    def _key(self, key: str | None) -> str | None: ...

    @abstractmethod
    async def _dispatch(
        self, request: CallRequest | ResumeRequest, sandbox: Sandbox | None
    ) -> CallResponse: ...

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
        expected_arguments: str | None = None,
    ) -> CallResponse:
        target = self._key(key)
        if target is None:
            return CallResponse(error="SandboxRunner.call needs a key")
        request = _call(self.service, target, self.init, method, args, call_id, expected_arguments)
        return await self._dispatch(request, sandbox)

    async def resume(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str,
        expected_arguments: str | None = None,
    ) -> CallResponse:
        """Only observe the retained request. Losing the observer cannot stop it."""
        target = self._key(key)
        if target is None or not call_id:
            return _unknown()[1]
        request = _call(self.service, target, self.init, method, args, call_id, expected_arguments)
        return await self._dispatch(ResumeRequest.for_call(request), sandbox)


class RemoteRunner(_HostRunner):
    """Runs methods of the host's ``service``. ``key`` names the host-side instance,
    created from ``init`` on its first call."""

    needs_sandbox = False

    def __init__(
        self,
        endpoint: Endpoint,
        service: str,
        key: str,
        init: Mapping[str, object] | None = None,
        *,
        timeout: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> None:
        import httpx

        self.endpoint = endpoint
        self.service = service
        self.key = key
        self.init = dict(init or {})
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            trust_env=False, limits=httpx.Limits(max_connections=MAX_HOST_CONNECTIONS)
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> RemoteRunner:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def service_identity(self) -> str:
        return wire_digest(
            [super().service_identity(), self.key, self.endpoint.url, dict(self.endpoint.headers)]
        )

    def _key(self, key: str | None) -> str:
        return self.key

    async def _dispatch(
        self, request: CallRequest | ResumeRequest, sandbox: Sandbox | None
    ) -> CallResponse:
        endpoint = Endpoint(self.endpoint.url, dict(self.endpoint.headers))
        return (await _send(endpoint, request, self.timeout, self._client))[1]


class SandboxRunner(_HostRunner):
    """Runs methods of ``service`` (a name in ``SandboxSpec.services``) on ``sandbox``'s
    host, one instance per ``key`` (a tool passes its thread id), created from ``init``.
    A connect credential the host rejects is refreshed once through
    :meth:`Sandbox.endpoint`.

    ``client`` shares one HTTP connection pool across runners: a process that makes
    many short-lived runners passes the same client to each, so a call reuses an open
    connection to the host instead of a new TLS handshake. The runner never closes a
    client it was given; without one it makes its own and :meth:`close` closes it."""

    needs_sandbox = True

    def __init__(
        self,
        service: str,
        init: Mapping[str, object] | None = None,
        *,
        timeout: float = DEFAULT_CALL_TIMEOUT_S,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        import httpx

        self.service = service
        self.init = dict(init or {})
        self.timeout = timeout
        self._owned = client is None
        self._client = client or httpx.AsyncClient(
            trust_env=False, limits=httpx.Limits(max_connections=MAX_HOST_CONNECTIONS)
        )

    async def close(self) -> None:
        if self._owned:
            await self._client.aclose()

    async def __aenter__(self) -> SandboxRunner:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def _key(self, key: str | None) -> str | None:
        return key

    async def _dispatch(
        self, request: CallRequest | ResumeRequest, sandbox: Sandbox | None
    ) -> CallResponse:
        timeout, client = self.timeout, self._client
        endpoint = await sandbox.endpoint() if sandbox is not None else None
        if sandbox is None or endpoint is None:
            if isinstance(request, ResumeRequest):
                return _unknown()[1]
            return CallResponse(error="this sandbox serves no services (SandboxSpec.services)")
        status, response = await _send(endpoint, request, timeout, client)
        if status == HTTPStatus.UNAUTHORIZED:
            endpoint = await sandbox.endpoint(refresh=True)
            if endpoint is None:
                return _unknown()[1]
            _, response = await _send(endpoint, request, timeout, client)
        return response


async def call_host(
    endpoint: Endpoint,
    service: str,
    method: str,
    args: Mapping[str, object],
    *,
    key: str,
    init: Mapping[str, object] | None = None,
    timeout: float = DEFAULT_CALL_TIMEOUT_S,
    call_id: str | None = None,
) -> CallResponse:
    """``POST /v1/call`` to a service host. Transport failures become error responses."""
    request = _call(service, key, init or {}, method, args, call_id)
    return (await _send(endpoint, request, timeout))[1]


def _call(
    service: str,
    key: str,
    init: Mapping[str, object],
    method: str,
    args: Mapping[str, object],
    call_id: str | None,
    expected_arguments: str | None = None,
) -> CallRequest:
    return CallRequest(
        service=service,
        key=key,
        init=_wire_fields(init),
        method=method,
        args=_wire_fields(args),
        call_id=uuid4().hex if call_id is None else call_id,
        expected_arguments=expected_arguments,
    )


async def _send(
    endpoint: Endpoint,
    request: CallRequest | ResumeRequest,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[int | None, CallResponse]:
    """One call to a service host; a long one beats the caller's activity while it runs."""
    async with heartbeating():
        return await _post(endpoint, request, timeout, client)


async def _post(
    endpoint: Endpoint,
    request: CallRequest | ResumeRequest,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[int | None, CallResponse]:
    """The call's reply. A caller that gives up on the call (it is cancelled, times out, or
    loses the connection) tells the host to stop it first."""
    import httpx

    if client is None:
        async with httpx.AsyncClient(trust_env=False) as owned:
            return await _post(endpoint, request, timeout, owned)
    observing = isinstance(request, ResumeRequest)
    if isinstance(request, ResumeRequest):
        route, expected = Route.RESUME, request.fingerprint
        body = request.model_dump_json()
    elif request.expected_arguments is not None:
        route, expected = Route.VERIFIED, request.fingerprint()
        body = VerifiedCall(request=request).model_dump_json()
    else:
        route, expected = Route.CALL, None
        body = request.model_dump_json(exclude_none=True)
    try:
        async with asyncio.timeout(timeout):
            response = await client.post(
                endpoint.url.rstrip("/") + route,
                content=body.encode(),
                headers={"Content-Type": "application/json", **endpoint.headers},
                timeout=timeout,
                follow_redirects=False,
            )
        status, data = response.status_code, response.content
    except asyncio.CancelledError:
        if not observing:
            await _abandon(endpoint, request.call_id, client)
        raise
    except (OSError, httpx.HTTPError):
        if not observing:
            await _abandon(endpoint, request.call_id, client)
        return _unknown()
    return _reply(status, data, expected)


def _unknown() -> tuple[None, CallResponse]:
    return None, CallResponse(
        error="service host did not confirm the result and the call may have run",
        uncertain=True,
    )


def _reply(status: int, data: bytes, expected: str | None) -> tuple[int | None, CallResponse]:
    """A proxy status or incomplete body cannot confirm either success or rejection."""
    try:
        value = decode_object(data.decode("utf-8"))
        if not {"text", "images", "error", "terminal"} <= value.keys():
            return _unknown()
        response = CallResponse.model_validate(value, strict=True)
    except (ValueError, RecursionError):
        return _unknown()
    if status == HTTPStatus.UNAUTHORIZED and response == CallResponse(
        error="bad or missing bearer token"
    ):
        return status, response
    if response.observed != expected or (response.terminal and response.error is not None):
        return _unknown()
    if status == HTTPStatus.OK:
        # Older hosts can report an exception after partial execution without a flag.
        if response.error is not None:
            return status, response.model_copy(update={"uncertain": True})
        if response.uncertain:
            return _unknown()
        return status, response
    if response.error and response == CallResponse(error=response.error):
        if status == HTTPStatus.NOT_FOUND and response.error.startswith("unknown service"):
            return status, response
    return _unknown()


async def _abandon(endpoint: Endpoint, call_id: str, client: httpx.AsyncClient) -> None:
    """Tell the host to stop ``call_id``, waiting at most ``CANCEL_SEND_S``. Never raises:
    a host that cannot be reached has nothing to answer."""

    async def send() -> None:
        with contextlib.suppress(Exception):
            async with asyncio.timeout(CANCEL_SEND_S):
                await client.post(
                    endpoint.url.rstrip("/") + Route.CANCEL,
                    content=CancelRequest(call_id=call_id).model_dump_json().encode(),
                    headers={"Content-Type": "application/json", **endpoint.headers},
                    timeout=CANCEL_SEND_S,
                    follow_redirects=False,
                )

    # Shielded: a caller cancelled again stops waiting, and the cancel is still sent.
    await asyncio.shield(asyncio.ensure_future(send()))
