"""Keep a hosting activity's routing and retry metadata out of a local agent run."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from temporalio import activity

# Match only the hosting task. A nested worker has a different task token.
_host: ContextVar[bytes | None] = ContextVar("actant_local_host", default=None)


@contextmanager
def local_driver() -> Iterator[None]:
    """The application can still inspect and heartbeat its own Temporal activity."""
    token = _host.set(activity.info().task_token if activity.in_activity() else None)
    try:
        yield
    finally:
        _host.reset(token)


def bound_activity() -> activity.Info | None:
    if not activity.in_activity():
        return None
    info = activity.info()
    return None if info.task_token == _host.get() else info


def attempt() -> int:
    info = bound_activity()
    return info.attempt if info else 1


def retried_host() -> bool:
    """A fresh local run cannot prove what a prior delivery of its host already did."""
    return activity.in_activity() and bound_activity() is None and activity.info().attempt > 1
