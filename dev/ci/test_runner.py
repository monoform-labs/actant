"""Small tests for the CI harness. Run these before the expensive suite."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from dev.ci.run import Report, assign, databases, read_report, run_all, verify


def report(*files: str) -> Report:
    cases = [f"{path}::test" for path in files]
    return {
        "files": list(files),
        "collected": cases,
        "finished": cases.copy(),
        "skips": {},
        "seconds": {},
    }


def test_new_and_empty_files_are_assigned_once() -> None:
    data = report("slow", "new", "fast")
    data["files"].append("empty")
    data["collected"].extend(f"new::test[{n}]" for n in range(10))
    groups = assign(data, {"slow": 5, "fast": 1}, 2)
    assert groups == [["slow"], ["empty", "fast", "new"]]


def test_database_ports_are_unique_and_local() -> None:
    db = "postgresql+asyncpg://postgres@127.0.0.1:5432/actant_core_test"
    assert databases(db) == [db]
    for bad in ("", db + "\n" + db, db.replace("127.0.0.1", "example.org"), db + "2"):
        with pytest.raises(ValueError):
            databases(bad)


def test_dropped_repeated_and_unexpected_skipped_tests_fail() -> None:
    expected = report("one", "two")
    a, b = report("one"), report("two")
    verify(expected, [a, b])
    with pytest.raises(ValueError, match="Files"):
        verify(expected, [a, a])
    b["collected"].append("unexpected")
    with pytest.raises(ValueError, match="Collection"):
        verify(expected, [a, b])
    b = report("two")
    b["skips"]["two::test"] = "database missing"
    with pytest.raises(ValueError, match="Unexpected skip"):
        verify(expected, [a, b])
    b["finished"].clear()
    with pytest.raises(ValueError, match="Execution"):
        verify(expected, [a, b])


def test_collection_level_skip_must_match_discovery() -> None:
    expected = report("one")
    expected["skips"]["tests/infra/test_s3_presign_live.py"] = (
        "needs ACTANT_TEST_S3_ENDPOINT, ACTANT_TEST_S3_BUCKET and AWS credentials"
    )
    with pytest.raises(ValueError, match="Module skips"):
        verify(expected, [report("one")])
    verify(expected, [expected])


def test_missing_or_truncated_report_fails(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text(json.dumps(report("one")))
    with pytest.raises(FileNotFoundError):
        read_report(tmp_path, collect=False)
    (tmp_path / "tests.xml").write_text("<testsuites/>")
    with pytest.raises(ValueError, match="Incomplete JUnit"):
        read_report(tmp_path, collect=False)


def test_child_failure_stops_the_remaining_process_groups(tmp_path: Path) -> None:
    with (
        patch("dev.ci.run.subprocess.Popen") as spawn,
        patch("dev.ci.run.os.killpg") as kill,
    ):
        failed, running = Mock(pid=123), Mock(pid=456)
        failed.poll.return_value = 1
        running.poll.return_value = None
        spawn.side_effect = [failed, running]
        with pytest.raises(SystemExit, match="pytest exited with 1"):
            run_all(tmp_path, ["db1", "db2"], [["a"], ["b"]])
        assert spawn.call_count == 2
        assert {call.args[0] for call in kill.call_args_list} == {123, 456}
        assert failed.wait.called and running.wait.called
