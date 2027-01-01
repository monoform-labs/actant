"""LLM error types."""

from __future__ import annotations


class StreamCancelled(Exception):
    """Raised when a stream listener requests cancellation mid-generation."""


class StreamInterrupted(RuntimeError):
    """An answer that did not finish: refused, filtered, out of length, or cut off. No
    provider returns one. ``retryable``: another attempt can succeed; ``tokens``: what this
    one used, when the server said."""

    def __init__(self, message: str, *, retryable: bool, tokens: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.tokens = tokens
