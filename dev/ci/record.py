"""Pytest hooks for a single process. Loaded only by dev.ci.run."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pytest

files: list[str] = []
finished: list[str] = []
skips: dict[str, str] = {}
durations: defaultdict[str, float] = defaultdict(float)


def pytest_collectstart(collector: pytest.Collector) -> None:
    if isinstance(collector, pytest.File):
        # Keep files which are empty or skipped at import time.
        files.append(collector.nodeid)


def _skip(report: pytest.CollectReport | pytest.TestReport) -> None:
    if report.skipped:
        reason = report.longrepr
        if isinstance(reason, tuple):
            reason = reason[-1]
        skips[report.nodeid] = str(reason).removeprefix("Skipped: ")


def pytest_collectreport(report: pytest.CollectReport) -> None:
    _skip(report)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    _skip(report)
    durations[report.nodeid.partition("::")[0]] += report.duration
    if report.when == "teardown":
        finished.append(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    data = {
        "files": files,
        "collected": [item.nodeid for item in session.items],
        "finished": finished,
        "skips": skips,
        "seconds": {name: round(value, 3) for name, value in durations.items()},
    }
    Path(os.environ["ACTANT_CI_REPORT"]).write_text(json.dumps(data, indent=2) + "\n")
