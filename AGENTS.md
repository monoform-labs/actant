# Actant

An agent runtime on Temporal and Postgres. Start with `docs/architecture.md`.

## Good code is not more code

- Working code does not have to mean more code. Before adding any, ask what can be deleted, and
  whether the part would be simpler rewritten from the ground up.
- Fix the cause. When a fix needs another flag, table, retry or special case, stop and rethink the
  data model, the data flow or the algorithm.
- One way to do each thing. A replacement deletes what it replaces, its tests included, in the same PR.
- Keep each function to one clear job, with plain conditions: no nested try/except, no silent
  retries, no probing for what an object supports.
- A PR that grows the code says what it deleted and why the rest is needed.
