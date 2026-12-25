"""Loops that wait or try again: each one ends, or goes on to the next caller."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pytest
from PIL import Image

from actant.infra.assets import fit_image
from actant.infra.sandbox import SandboxSpec, host
from actant.infra.sandbox.base import Endpoint
from actant.llm import rate_limit
from actant.llm.rate_limit import RateLimitConfig, RateLimiter
from actant.runtime.temporal.types import TemporalRuntimeConfig


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_a_size_no_picture_fits_is_refused(mode: str) -> None:
    picture = io.BytesIO()
    Image.new(mode, (64, 64)).save(picture, "PNG")
    with pytest.raises(ValueError, match="no picture fits"):
        fit_image(picture.getvalue(), max_bytes=10)


async def test_a_request_larger_than_the_budget_goes_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now, waits = [1000.0], [0]

    async def sleep(seconds: float) -> None:
        now[0] += seconds
        waits[0] += 1
        assert waits[0] < 10, "waits forever"

    monkeypatch.setattr(rate_limit.asyncio, "sleep", sleep)
    monkeypatch.setattr(rate_limit.time, "monotonic", lambda: now[0])
    limiter = RateLimiter(RateLimitConfig(tokens_per_minute=100, requests_per_minute=10))
    for tokens in (50, 101, 50):  # each of the last two waits for the window to empty
        async with limiter.reserve(tokens):
            pass
    assert waits[0] == 2


def test_an_interval_or_limit_of_nothing_is_refused() -> None:
    for refused in (
        lambda: TemporalRuntimeConfig(attend_every_s=0),
        lambda: RateLimitConfig(tokens_per_minute=0, requests_per_minute=1),
        lambda: SandboxSpec(ready_timeout_s=0),
    ):
        with pytest.raises(ValueError):
            refused()


@dataclass
class _Connection:
    """``fails``: writing the request does."""

    fails: bool = False
    sent: list[str] = field(default_factory=list)
    sock = None
    will_close, status = True, 200

    def request(self, *_: object) -> None:
        if self.fails:
            raise BrokenPipeError
        self.sent.append("request")

    def getresponse(self) -> _Connection:
        return self

    def read(self) -> bytes:
        return b"{}"

    def close(self) -> None: ...


@pytest.mark.parametrize("new_fails", [False, True])
def test_a_request_is_written_to_one_reused_and_one_new_connection_at_most(
    monkeypatch: pytest.MonkeyPatch, new_fails: bool
) -> None:
    taken: list[str] = []
    reused, new = _Connection(fails=True), _Connection(fails=new_fails)
    reused.sock = type("Sock", (), {"settimeout": lambda *_: None})()  # type: ignore[assignment]
    monkeypatch.setattr(host, "_take_idle", lambda _: taken.append("reused") or reused)
    monkeypatch.setattr(host, "HTTPConnection", lambda *_, **__: taken.append("new") or new)
    endpoint = Endpoint(url="http://host:1")
    if new_fails:
        with pytest.raises(OSError):
            host.post(endpoint, "/call", b"{}", 1)
    else:
        assert host.post(endpoint, "/call", b"{}", 1) == (200, b"{}")
    assert taken == ["reused", "new"] and len(new.sent) == (0 if new_fails else 1)
