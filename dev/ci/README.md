# Actant CI tests

Use `uv run --extra dev --extra providers python -m pytest -q` for the
ordinary serial suite. The [CI workflow](../../.github/workflows/ci.yml)
runs the same tests in separate Python processes on one Linux runner.

- Pytest collects the entire suite first. The planner assigns whole files
  to the least loaded process, starting with the longest file. Unmeasured
  files get 0.1 seconds per test and empty files retain a nonzero weight.
- `slow-files.json` contains observed seconds for files taking at least
  three seconds. It affects order only. Each successful run produces a
  candidate replacement. Refresh it when the slowest worker consistently
  finishes well after its peers.
- Every process uses its own PostgreSQL server, temporary directory, pytest
  cache and JUnit report. All share the same source, locked environment
  and verified Temporal executable. Each Temporal server still gets a
  fresh database and a port assigned by the OS.
- Each PostgreSQL container uses a separate 1 GiB tmpfs limit for data and
  WAL. This avoids contention on the runner disk during concurrent commits.
  PostgreSQL still uses its normal transaction and sync settings. Check disk
  use and CPU in the job log before increasing the number of processes.
  These databases disappear with their containers. Never use this storage
  for persistent data.
- The job rejects a missing, repeated or newly skipped test and checks
  module skips against discovery. Review any legitimate skip change in
  `ALLOWED_SKIPS` alongside the test. Keep service-dependent tests running.
- CI retains test inventories, assignments, timings and JUnit XML for seven
  days. Inspect the worker log on failure. The runner stops sibling
  processes and never retries failed tests.

To compare worker counts, provide `ACTANT_TEST_DATABASES` as a whitespace
separated list of disposable PostgreSQL URLs. Each must address a separate
`127.0.0.1` port and the database `actant_core_test`. Set
`ACTANT_TEST_TEMPORAL_CLI` to the verified executable from the workflow.
Run from the repository root with a fresh output directory.

```sh
uv sync --locked --extra dev --extra providers
uv run --no-sync python -m pytest -q dev/ci
uv run --no-sync python -m dev.ci.run "$(mktemp -d)/reports"
```
