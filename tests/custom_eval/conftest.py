import pytest


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    """Run this directory's async tests under asyncio only.

    Overrides anyio's own fixture, which runs every async test once per
    installed backend (asyncio and trio). `custom-eval` always runs on
    asyncio, so no trio variants are collected here.
    """
    return "asyncio"
