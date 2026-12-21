# Runtime safety contracts

Treat the following as separate checks, even when the final thread status is the same.

* A send has an identity, an order within its thread and a durable disposition. The same operation can be retried after a workflow closes. Two messages with equal content can still be different operations.
* Cancellation targets one observed run and its children. A message queued for a successor stays eligible. If polling has not begun, a pending opening can be cancelled. A later accepted message cannot be dropped during cleanup.
* A turn publishes at most one decision. Only the inputs covered by the winning request count as processed. A refusal preserves its inputs without spending a model turn.
* A failed or duplicated attempt cannot publish another worker's tool result, retire a live owner, close a successor's sandbox or change the winning terminal reason.
* A projection and its pending delivery obligations commit together. A successful delivery can be retried, so external recipients must deduplicate by operation ID.
* A replayed history tests determinism. Separately test live worker changes with an outstanding activity and an older payload.

## Reproducing regressions

Run `python -m pytest tests/reliability`. Use a disposable loopback database named `actant_core_test` in `ACTANT_TEST_POSTGRES_URL` to include PostgreSQL. Each case owns an isolated schema. The local Temporal tests use scripted models. Pause at named activity or RPC boundaries, assert durable state before releasing the old worker, and retain a working sibling schedule for each regression.

## Cost of admission

Run `ACTANT_MEASURE_QUEUE=1 python -m pytest -q -s tests/reliability/test_admission_work.py` with the same disposable PostgreSQL server. Compare the number of SQL statements and nonnegative driver row counts for new arrivals, identical retries, conflicts and repair after rollback. Each size starts with a fresh schema and 256-character inputs. The last arrival is included in the total.

Times are diagnostics. Acquisition includes pool checkout and locking. Hold time covers the body of the transaction through commit. Elapsed time includes instrumentation. The oldest input's age is measured after the retry checks. No real delivery, model or application subscriber runs in this test.

PostgreSQL compares waiting `(key, position)` pairs with the canonical parent records for those keys. It returns a single boolean. A missing or unusual record triggers the ordered decoder in the same transaction. This avoids transferring the queue or trusting a derived owner after restores and older writes. The database still examines the waiting keys on each admission. Driver row counts exclude that work. Inspect `EXPLAIN (ANALYZE, BUFFERS)` before and after collecting statistics when changing the query. An ordinary join on fresh tables can rescan all parents for every input.

## Reading related threads

Use `thread_views(list(locked.values()))` within a single `thread_transactions` block for a read-only projection of a group. Results are keyed by agent and thread. Run order follows the store. Use `current_run_id` to identify the recorded owner and `snapshot.busy` to include unclaimed work and uncertain owners. Re-read after any write. A displayed result cannot authorize a later change.

The SQL reader checks exact locked identities, then fetches each recorded owner's generation and completion. Historical receipts and confirmed cancellations use the same validation as a single read. Adapters without grouped reads use their ordinary methods.

## Recovery fairness

Each channel still starts with the oldest due rows in its namespace and queue. If a full page has fewer than four distinct threads and repeats an owner, the built-in stores make one additional indexed query excluding those threads. Both reads share a cutoff. A manual `reconcile_pending(limit=N)` shares N attempts across both pages per channel.

A background poll reserves up to 32 places for the oldest page and up to 32 for the additional page. The pages use disjoint threads. That bounds a channel to 64 attempts and a thread to 32. A stale wake in another thread cannot push the tail of the original page into the next ten-second interval. There is no extra loop after a full page.

A sweep rotates one item per thread at a time, with at most two deliveries in flight per channel. Ordering within each thread is unchanged. After a callback error, that thread's remaining work waits for a fresh sweep. Leases and invocation evidence are rechecked by the existing delivery paths. Multiple workers may overlap, so recipients still need the durable operation ID.

The debug event `actant.recovery.scan` reports attempted and completed counts and age since the oldest due time. A retry can move that time forward. Zero attempts identify an empty poll. No work keys, user content or route identifiers are included.
