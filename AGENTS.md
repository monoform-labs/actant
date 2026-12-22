# Actant

An agent runtime on Temporal and Postgres. Start with `docs/architecture.md`.

## Delete and consolidate before you add

Work in this order. Good code is not more code.

1. **Delete.** Find what the change makes unnecessary, and what was already unused, and remove it.
2. **Consolidate.** Find the code that already does something close. Extend or merge it: one way to
   do each thing, never a second one beside it.
3. **Fix the data model.** When a fix needs another flag, table, retry or special case, or the same
   fact lives in two places, the model is wrong. Rewrite it, from the ground up if needed, so the
   case cannot come up.
4. **Then add**, only what is still missing.

- A replacement deletes what it replaces, its tests included, in the same PR. No shims.
- Keep each function to one clear job, with plain conditions: no nested try/except, no silent
  retries, no probing for what an object supports.
- A PR says what it deleted. One that grows the code says why the rest is needed.

## Migrations

- Start every migration with `just db-generate "a name"`, which compares the models with the scratch
  database. Never write schema statements by hand; if it gets one wrong, fix `dev/alembic/env.py`.
- Add by hand only what Alembic cannot see: data moves, checks and sequences.
- Never edit a migration a database already ran.
