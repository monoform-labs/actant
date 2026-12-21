"""Thread-bound operations. A due scan is advisory. Re-read under the thread lock."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Receipt:
    """An operation's current state and JSON payload within a single thread."""

    kind: str
    key: str
    data: dict[str, object]
    state: str = ""
    position: int = 0
    scope: str = ""
    ready_at: float | None = None


@dataclass(frozen=True, slots=True)
class Due:
    agent_id: str
    thread_id: str
    key: str


class ReceiptStore(Protocol):
    """Available only for the owner of the active thread transaction."""

    async def get(self, kind: str, key: str) -> Receipt | None: ...

    async def put(self, receipt: Receipt) -> None: ...

    async def ordered(self, kind: str, *, state: str | None = None) -> list[Receipt]: ...
