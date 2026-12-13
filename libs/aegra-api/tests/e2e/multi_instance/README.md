# Worker tests

The multi-instance and stress scripts use the Docker Compose setup described in their module docstrings.

For in-process checkpoint and stream tests, export `DATABASE_URL` and `REDIS_URL` for disposable services.
Use a dedicated database with no other Aegra servers attached because the tests run migrations and the reaper examines all active runs.

```sh
REDIS_BROKER_ENABLED=true uv run --package aegra-api pytest libs/aegra-api/tests/integration/test_worker_checkpointer_db.py libs/aegra-api/tests/integration/test_stream_order_db.py
```
