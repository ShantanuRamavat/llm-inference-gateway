"""Testcontainers fixtures: real Redis 7 and PostgreSQL 16, one of each per test session."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

# Ryuk (the reaper container) is flaky on some Docker Desktop setups; the fixtures' context
# managers stop the containers anyway.
os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")


def _docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _docker_available():
        return
    skip = pytest.mark.skip(reason="Docker is not available")
    for item in items:
        if "integration" in item.keywords and "no_docker" not in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def redis_url():
    from testcontainers.redis import RedisContainer

    with RedisContainer("redis:7-alpine") as c:
        host = c.get_container_host_ip()
        port = c.get_exposed_port(6379)
        yield f"redis://{host}:{port}/0"


@pytest.fixture(scope="session")
def postgres_url():
    from testcontainers.postgres import PostgresContainer

    with PostgresContainer("postgres:16-alpine", driver="asyncpg") as c:
        yield c.get_connection_url()
