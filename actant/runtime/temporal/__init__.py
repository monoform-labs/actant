"""Internal workflow and wire contracts. Use actant.runtime.AgentRuntime."""

from typing import TYPE_CHECKING

from actant.runtime.temporal.types import TemporalRuntimeConfig

if TYPE_CHECKING:
    from actant.runtime.temporal.workflow import AgentThreadWorkflow


def __getattr__(name: str) -> object:
    # Receipt readers and payload decoders do not need the activity registry.
    if name == "AgentThreadWorkflow":
        from actant.runtime.temporal.workflow import AgentThreadWorkflow

        return AgentThreadWorkflow
    raise AttributeError(name)


__all__ = ["AgentThreadWorkflow", "TemporalRuntimeConfig"]
