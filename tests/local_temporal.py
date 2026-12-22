"""Start a fresh Temporal server using CI's pinned CLI or the local SDK default."""

import os

from temporalio.testing import WorkflowEnvironment


async def start_temporal() -> WorkflowEnvironment:
    return await WorkflowEnvironment.start_local(
        dev_server_existing_path=os.environ.get("ACTANT_TEST_TEMPORAL_CLI"),
    )
