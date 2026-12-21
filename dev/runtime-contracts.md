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
