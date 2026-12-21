"""Evidence is a bounded external reference. Losing a verdict reply must be safe."""

import asyncio
import pytest
from test_effect_claims import create, claim

from actant.infra.sandbox.base import SandboxSpec
from actant.infra.sandbox.store import SandboxRecord
from actant.runtime import (
    effects,
    reconcile_sandbox_absence,
    reconcile_tool_effect,
    resources,
    tool_effect,
)
from actant.runtime.cancellation import record_cancelled
from actant.tools.base import ToolResult


async def uncertain(stores):
    call = await create(stores)
    setup = await claim(stores, call)
    assert setup
    invoked = await effects.begin(stores, call, setup)
    assert invoked
    assert await effects.finish(stores, call, invoked, ToolResult.fail("unknown"), uncertain=True)
    return invoked.operation_id


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        b"bytes",
        False,
        ["path"],
        " ",
        "secret\x00value",
        "\ud800",
        "a\nsecret",
        "\u200b",
        "é" * 257,
    ],
)
async def test_an_invalid_reference_cannot_remove_either_obligation(stores, invalid):
    key = await uncertain(stores)
    owner = resources.Owner("a", "t", "run", 1)
    held = SandboxRecord("t", "", SandboxSpec(), owner.id, "lease", "unknown")
    assert await stores.sandboxes.exchange(None, held)
    assert await record_cancelled(stores, "a", "t")
    with pytest.raises(ValueError, match="evidence") as error:
        await reconcile_tool_effect(
            stores, "a", "t", "call", operation_id=key, applied=True, evidence=invalid
        )
    assert "secret" not in str(error.value)
    with pytest.raises(ValueError, match="evidence") as error:
        await reconcile_sandbox_absence(
            stores,
            "a",
            "t",
            "run",
            lease_id="lease",
            provider_id="",
            transition="unknown",
            evidence=invalid,
        )
    assert "secret" not in str(error.value)
    current = await tool_effect(stores, "a", "t", "call")
    assert current and current.state == "unresolved"
    assert await stores.sandboxes.get("t") == held


async def test_one_verdict_wins_even_if_both_hosts_repeat(stores):
    key = await uncertain(stores)

    async def decide(choice):
        return await reconcile_tool_effect(
            stores, "a", "t", "call", operation_id=key, applied=choice, evidence="é" * 256
        )

    results = await asyncio.gather(
        *(decide(choice) for choice in [True, False] * 3), return_exceptions=True
    )
    winner = await tool_effect(stores, "a", "t", "call")
    assert winner and winner.state == "reconciled"
    assert results.count(winner) == 3
    assert sum(isinstance(r, ValueError) for r in results) == 3
    assert await decide(winner.applied) == winner
