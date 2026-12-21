"""Exercise the same contracts with isolated in-memory and PostgreSQL projections."""

import pytest

from actant.runtime.stores import RuntimeStores


@pytest.fixture
def stores(runtime_stores: RuntimeStores) -> RuntimeStores:
    return runtime_stores
