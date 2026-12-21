"""Run the complete Actant suite on one Linux runner with isolated Postgres servers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TypedDict
from xml.etree import ElementTree

from sqlalchemy.engine import make_url

# A missing capability may become available. A new skip needs explicit review.
ALLOWED_SKIPS = {
    "tests/infra/test_s3_presign_live.py": "needs ACTANT_TEST_S3_ENDPOINT, ACTANT_TEST_S3_BUCKET and AWS credentials",
    "tests/infra/test_sandbox_seed_s3.py": "needs s5cmd",
    "tests/test_sandbox_access.py::test_as_root_the_os_refuses_another_agents_files": "needs root, useradd and runuser (a sandbox)",
    "tests/test_service.py::test_s5cmd_retries_a_failed_part_without_refetching_the_others": "needs the s5cmd binary",
}


# Defer cancellation until the newly spawned process has been registered.
# Raising directly inside Popen can orphan a process in its own session.
_cancelled = 0


def cancel(signum: int, _frame: object) -> None:
    global _cancelled
    _cancelled = signum


def check_cancelled() -> None:
    if _cancelled:
        raise SystemExit(128 + _cancelled)


class Report(TypedDict):
    files: list[str]
    collected: list[str]
    finished: list[str]
    skips: dict[str, str]
    seconds: dict[str, float]


def assign(inventory: Report, weights: dict[str, float], count: int) -> list[list[str]]:
    cases = Counter(case.partition("::")[0] for case in inventory["collected"])
    groups: list[list[str]] = [[] for _ in range(count)]
    loads = [0.0] * count

    def estimate(path: str) -> float:
        return weights.get(path, max(1, cases[path]) * 0.1)

    for path in sorted(inventory["files"], key=lambda p: (-estimate(p), p)):
        index = loads.index(min(loads))
        groups[index].append(path)
        loads[index] += estimate(path)
    return [sorted(group) for group in groups]


def verify(inventory: Report, reports: list[Report]) -> None:
    def compare(label: str, expected: list[str], actual: list[str]) -> None:
        wanted, seen = Counter(expected), Counter(actual)
        if wanted != seen or len(wanted) != len(expected):
            raise ValueError(
                f"{label} mismatch or duplicate. Missing {wanted - seen}, extra {seen - wanted}"
            )

    compare("Files", inventory["files"], [f for r in reports for f in r["files"]])
    compare("Collection", inventory["collected"], [n for r in reports for n in r["collected"]])
    compare("Execution", inventory["collected"], [n for r in reports for n in r["finished"]])
    skips = {k: v for report in reports for k, v in report["skips"].items()}
    for case, reason in skips.items():
        if ALLOWED_SKIPS.get(case) != reason:
            raise ValueError(f"Unexpected skip: {case} ({reason})")
    if {k: v for k, v in skips.items() if "::" not in k} != inventory["skips"]:
        raise ValueError("Module skips differ from serial discovery")
    print(f"Verified {len(inventory['collected'])} items. Skips including modules: {skips}")


def databases(raw: str) -> list[str]:
    values = raw.split()
    ports = set()
    for value in values:
        url = make_url(value)
        if url.host != "127.0.0.1" or url.database != "actant_core_test":
            raise ValueError("Expected local disposable actant_core_test databases")
        ports.add(url.port or 5432)
    if not values or len(ports) != len(values):
        raise ValueError("Each test process needs a distinct PostgreSQL port")
    return values


def read_report(folder: Path, *, collect: bool) -> Report:
    data: Report = json.loads((folder / "report.json").read_text())
    if not collect:
        cases = ElementTree.parse(folder / "tests.xml").findall(".//testcase")
        skipped_modules = sum("::" not in case for case in data["skips"])
        if len(cases) != len(data["finished"]) + skipped_modules:
            raise ValueError(f"Incomplete JUnit report in {folder}")
    return data


def run_all(root: Path, urls: list[str], groups: list[list[str]] | None = None) -> list[Report]:
    collect = groups is None
    children: dict[Path, subprocess.Popen[bytes]] = {}
    try:
        for index, url in enumerate(urls):
            check_cancelled()
            folder = root / ("discovery" if collect else f"worker-{index + 1}")
            temp = folder / "tmp"
            temp.mkdir(parents=True)
            env = dict(os.environ)
            env.pop("ACTANT_TEST_DATABASES", None)
            env.update(
                ACTANT_TEST_POSTGRES_URL=url,
                ACTANT_CI_REPORT=str(folder / "report.json"),
                TMPDIR=str(temp),
                PYTHONDONTWRITEBYTECODE="1",
            )
            args = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "dev.ci.record",
                "-o",
                f"cache_dir={folder / 'cache'}",
                f"--basetemp={folder / 'pytest'}",
            ]
            if groups is None:
                args.append("--collect-only")
            else:
                if not groups[index]:
                    raise ValueError("Refusing to run pytest with an empty file list")
                args.extend(
                    ["--durations=10", f"--junitxml={folder / 'tests.xml'}", *groups[index]]
                )
            print(f"Starting {folder.name}", flush=True)
            with (folder / "log").open("wb") as log:
                children[folder] = subprocess.Popen(
                    args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )

        pending = children.copy()
        while pending:
            check_cancelled()
            for folder, child in list(pending.items()):
                code = child.poll()
                if code is None:
                    continue
                del pending[folder]
                if not collect or code != 0:
                    print(f"::group::{folder.name}", flush=True)
                    print((folder / "log").read_text(errors="replace"), flush=True)
                    print("::endgroup::", flush=True)
                if code != 0:
                    raise SystemExit(f"{folder.name}: pytest exited with {code}")
            if pending:
                time.sleep(0.2)
        return [read_report(folder, collect=collect) for folder in children]
    except BaseException:
        # Stop the entire process group, including any live Temporal servers.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for child in children.values():
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    continue
            for child in children.values():
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
        raise


def main(root: Path) -> None:
    urls = databases(os.environ["ACTANT_TEST_DATABASES"])
    root.mkdir()  # A previous attempt must never supply a missing report.
    inventory = run_all(root, urls[:1])[0]
    weights = json.loads(Path(__file__).with_name("slow-files.json").read_text())
    groups = assign(inventory, weights, len(urls))
    (root / "assignment.json").write_text(json.dumps(groups, indent=2) + "\n")
    reports = run_all(root, urls, groups)
    verify(inventory, reports)
    slow = {k: v for report in reports for k, v in report["seconds"].items() if v >= 3}
    (root / "slow-files.json").write_text(json.dumps(slow, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    main(Path(sys.argv[1]).resolve())
    check_cancelled()
