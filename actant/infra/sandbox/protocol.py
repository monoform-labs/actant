"""The typed messages between a worker, a sandbox's entrypoint and its service host.

HTTP bodies (:class:`CallRequest`, :class:`CallResponse`) are JSON on the wire;
the launch configuration (:class:`HostConfig`) is one JSON document on the
entrypoint's command line. Both sides parse into these models, so a malformed
message fails validation at the boundary instead of deep inside a handler.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Route(StrEnum):
    #: ``POST`` a :class:`CallRequest`; the reply is a :class:`CallResponse`.
    CALL = "/v1/call"
    #: ``POST`` a :class:`CancelRequest`: the caller gave up on that call; stop it.
    CANCEL = "/v1/cancel"
    #: Close every instance, answer, and exit.
    SHUTDOWN = "/v1/shutdown"


class Header(StrEnum):
    AUTHORIZATION = "Authorization"
    CONNECTION = "Connection"
    CONTENT_LENGTH = "Content-Length"
    CONTENT_TYPE = "Content-Type"


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True)


class CallRequest(_Message):
    service: str
    key: str
    method: str
    init: dict[str, Any] = Field(default_factory=dict)
    args: dict[str, Any] = Field(default_factory=dict)
    #: Names this call. The host runs a call id once: the same request sent again while it
    #: runs, or before its result was delivered, waits for that run instead of starting
    #: another; a different request under a known id is refused (409). A caller that may
    #: send a call again (a retried tool call) gives it a stable id; the default is fresh.
    call_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1)


class CancelRequest(_Message):
    call_id: str = Field(min_length=1)


class InlineSource(_Message):
    #: The bytes, base64-encoded in the response.
    data_b64: str


class Image(_Message):
    """One image a service method returned. ``name`` is its sandbox-relative path, or
    ``image-<n>`` for bytes. Images cross the sandbox boundary only as bytes: the sandbox
    and the worker keep separate storage, so the worker stores them in its own
    (:func:`actant.tools.service.to_tool_result`)."""

    name: str
    media_type: str
    source: InlineSource
    #: What the image shows; the model reads it right before the image, in place of
    #: ``Image <name>:``.
    caption: str | None = None


class CallResponse(_Message):
    text: str = ""
    images: list[Image] = Field(default_factory=list)
    error: str | None = None
    #: The method's result ends the agent's run, as a terminal tool result does
    #: (``MetadataKey.TERMINAL``). Never set on an error.
    terminal: bool = False
    #: No service answered: the sandbox or the way to it is gone, and the call may have run.
    #: Set with an error, by the caller's side. One that only took too long is not.
    unanswered: bool = False

    def to_json(self) -> bytes:
        return self.model_dump_json().encode()


class ServiceConfig(_Message):
    """A service served from worker processes beside the host (:mod:`actant.infra.sandbox.processes`):
    its keys' calls leave the host's interpreter, so they never queue for its GIL."""

    #: ``"pkg.mod:Class"``.
    path: str
    #: Worker processes; each key is served by one, dealt in turn on its first call.
    #: ``0`` serves the service in the host.
    processes: int = Field(default=0, ge=0)
    #: Each worker's environment over the host's (its share of a pool, say).
    env: dict[str, str] = Field(default_factory=dict)


class WorkerConfig(_Message):
    """``python -m actant.infra.sandbox.worker '<WorkerConfig JSON>' <fd>``: one worker of a service."""

    service: str
    path: str
    scrub: list[str] = Field(default_factory=list)


class HostConfig(_Message):
    #: Service name to ``"pkg.mod:Class"``, or a :class:`ServiceConfig` placing it.
    services: dict[str, str | ServiceConfig] = Field(min_length=1)
    #: ``0`` picks a free port.
    port: int = Field(default=8080, ge=0, le=65535)
    bind: str = "0.0.0.0"
    #: An inherited socket the host writes its port to once it accepts connections.
    ready_fd: int | None = None
    #: Names :func:`actant.infra.sandbox.host.script_env` removes.
    scrub: list[str] = Field(default_factory=list)
