"""Reconcile the ordered legacy prefix with durable signals in a mixed deployment."""

from dataclasses import replace

from actant.runtime.temporal.types import InboundMessage


class Carried:
    def __init__(self, offered: list[InboundMessage]) -> None:
        self._legacy = [m for m in offered if m.legacy]
        self._keyed = {m.key: m for m in self._legacy if m.key is not None}
        self._identified: dict[str, InboundMessage | None] = {}
        self._new: list[InboundMessage] = []

    def conflicts(self, stored: InboundMessage) -> bool:
        if stored.key is None or stored.key not in self._keyed:
            return False
        return self._keyed[stored.key] != replace(stored, request_id=None, position=None)

    def identify(self, stored: InboundMessage) -> None:
        """Even a withdrawn receipt displaces its matching legacy copy."""
        if stored.key is not None and stored.key in self._keyed and not self.conflicts(stored):
            self._identified[stored.key] = None

    def select(self, stored: InboundMessage) -> None:
        if stored.key is not None and stored.key in self._keyed:
            self._identified[stored.key] = stored
        else:
            self._new.append(stored)

    def messages(self) -> list[InboundMessage]:
        prefix = []
        for message in self._legacy:
            selected = (
                self._identified.get(message.key, message) if message.key is not None else message
            )
            if selected is not None:
                prefix.append(selected)
        return [*prefix, *self._new]
