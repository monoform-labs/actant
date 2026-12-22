"""A tool call's arguments as one unambiguous JSON object that Postgres can store."""

from __future__ import annotations

import json
import math
from typing import cast

from actant.core import JSONObject


def encode_arguments(value: object) -> str:
    """A provider's structured arguments as JSON text."""
    if not isinstance(value, dict):
        raise ValueError("structured tool arguments must be a JSON object")
    _check(value)
    return json.dumps(value)


def parse_arguments(text: str) -> JSONObject:
    """The object ``text`` holds. Raises ``ValueError`` for anything cut short or ambiguous."""
    try:
        value = json.loads(text, object_pairs_hook=_object)
    except RecursionError:
        raise ValueError("tool arguments are nested too deeply") from None
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    _check(value)
    return cast(JSONObject, value)


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("tool arguments name a field twice")
    return fields


def _check(value: object) -> None:
    """What JSON text can hold and a jsonb column cannot."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if not all(isinstance(name, str) for name in item):
                raise ValueError("tool arguments name a field with something other than text")
            pending += [*item, *item.values()]
        elif isinstance(item, list):
            pending += item
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("tool arguments hold a number that is not finite")
        elif isinstance(item, str) and ("\0" in item or not _encodable(item)):
            raise ValueError("tool arguments hold text that cannot be stored")
        elif item is not None and not isinstance(item, str | int | float):
            raise ValueError(f"tool arguments hold a {type(item).__name__}")


def _encodable(text: str) -> bool:
    return not any("\ud800" <= character <= "\udfff" for character in text)
