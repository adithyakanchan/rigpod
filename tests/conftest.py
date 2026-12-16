"""Shared pytest fixtures for rigpod tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio

from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.service import RigpodService
from tests.fake_runtime import FakeGpuProvider, FakeRuntime


@pytest.fixture
def tmp_config(tmp_path: Path) -> RigpodConfig:
    cfg = RigpodConfig(
        data_root=tmp_path / "data",
        socket_path=tmp_path / "run" / "rigpod.sock",
        reconcile_interval_seconds=60.0,
        ssh_host="gpu",
    )
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def fake_runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def fake_gpu() -> FakeGpuProvider:
    return FakeGpuProvider()


@pytest_asyncio.fixture
async def service(
    tmp_config: RigpodConfig,
    fake_runtime: FakeRuntime,
    fake_gpu: FakeGpuProvider,
) -> AsyncIterator[RigpodService]:
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(
        config=tmp_config,
        db=db,
        runtime=fake_runtime,
        gpu_provider=fake_gpu,
        start_callback_server=False,
    )
    await svc.start()
    try:
        yield svc
    finally:
        await svc.stop()
        db.close()
