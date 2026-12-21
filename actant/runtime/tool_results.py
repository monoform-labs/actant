"""Copy a tool's response at the return boundary, before any further await."""

import json

from actant.infra.blocks import BLOCKS, CompactionBlock
from actant.llm.arguments import encode_arguments
from actant.tools.base import MetadataKey, ToolResult


def snapshot(result: ToolResult) -> ToolResult:
    """Store only a self-contained result representable in history on every backend."""
    if not isinstance(result, ToolResult) or not isinstance(result.metadata, dict):
        raise ValueError("invalid tool response")
    if result.error is not None and not isinstance(result.error, str):
        raise ValueError("expected text for a tool error")
    metadata = dict(result.metadata)
    for key in (MetadataKey.ARTIFACTS, "operation_id", "effect"):
        metadata.pop(key, None)
    if result.error is not None or metadata.get(MetadataKey.TERMINAL) is not True:
        metadata.pop(MetadataKey.TERMINAL, None)

    blocks = None
    if result.content_blocks is not None:
        blocks = BLOCKS.validate_python(result.content_blocks)
        if any(isinstance(block, CompactionBlock) for block in blocks):
            raise ValueError("a tool cannot compact history")
    # Use the same strict JSON rules as requests and human responses. Rebuild
    # from the serialized form so a caller cannot mutate nested metadata later.
    response = ToolResult(
        output=result.output, error=result.error, metadata=metadata, content_blocks=blocks
    )
    data = json.loads(encode_arguments(response.to_dict()))
    return ToolResult(
        output=data.get("result"),
        error=data.get("error"),
        metadata=data.get("metadata", {}),
        content_blocks=BLOCKS.validate_python(data["content_blocks"])
        if data.get("content_blocks")
        else None,
    )
