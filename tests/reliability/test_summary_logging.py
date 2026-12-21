"""Background failures can carry private provider text in their cause."""

from unittest.mock import AsyncMock, Mock

import pytest
from temporalio.exceptions import ActivityError, ChildWorkflowError

import actant.runtime.temporal.workflow as flows


@pytest.mark.parametrize("job", ["child", "store"])
async def test_workflow_summary_warning_only_reports_error_type(monkeypatch, job):
    logger = Mock()
    monkeypatch.setattr(flows.workflow, "logger", logger)
    if job == "store":
        error = ActivityError(
            "outer",
            scheduled_event_id=1,
            started_event_id=2,
            identity="worker",
            activity_type="store",
            activity_id="one",
            retry_state=None,
        )
        error.__cause__ = ValueError("private transcript")
        monkeypatch.setattr(
            flows.workflow, "execute_activity_method", AsyncMock(side_effect=error)
        )
        await flows._store(Mock())
    else:
        failure = ChildWorkflowError(
            "outer",
            namespace="app",
            workflow_id="summary",
            run_id="r",
            workflow_type="child",
            initiated_event_id=1,
            started_event_id=2,
            retry_state=None,
        )
        failure.__cause__ = ValueError("private transcript")
        flow = flows.AgentThreadWorkflow()
        monkeypatch.setattr(flow, "_summary_job", AsyncMock(side_effect=failure)())
        assert await flow._take_summary() is None
    logger.warning.assert_called_once()
    template, *args = logger.warning.call_args.args
    message = template % tuple(args)
    assert "private transcript" not in message
    assert "ValueError" in message
