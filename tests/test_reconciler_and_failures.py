"""Failure & reconciler tests: mid-pull restart, mid-job restart, external delete, hostile symlinks."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.errors import ConflictError
from rigpod.models import (
    CreatePodRequest,
    PodStatus,
    ProcessStatus,
    StartPodRequest,
    StartProcessRequest,
)
from rigpod.runtime.base import ContainerSpec
from rigpod.service import RigpodService
from tests.fake_runtime import FakeContainer, FakeGpuProvider, FakeRuntime


async def _wait_running(service: RigpodService, pod_id: str):
    for _ in range(100):
        pod = await service.get_pod(pod_id)
        if pod.status == PodStatus.RUNNING:
            return pod
        await asyncio.sleep(0.02)
    raise AssertionError("Pod did not become RUNNING")


async def test_service_restarted_mid_pull_releases_gpu(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    gate = threading.Event()
    fake_runtime.pull_gate = gate

    db1 = StateDB(tmp_config.db_path)
    svc1 = RigpodService(tmp_config, db1, fake_runtime, fake_gpu)
    await svc1.start()

    pod = await svc1.create_pod(
        CreatePodRequest(
            name="mid-pull",
            image="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
            gpuCount=1,
            keepAlive=True,
        )
    )
    await asyncio.sleep(0.05)
    assert (await svc1.get_capacity()).freeGpuCount == 0

    # Simulate abrupt service kill mid-pull (do not let pull finish)
    await svc1.stop()
    gate.set()
    db1.close()

    # Restart service against same SQLite DB & runtime
    db2 = StateDB(tmp_config.db_path)
    svc2 = RigpodService(tmp_config, db2, fake_runtime, fake_gpu)
    await svc2.start()
    try:
        recovered = await svc2.get_pod(pod.podId)
        assert recovered.status == PodStatus.ERROR
        assert "restarted" in (recovered.error or "").lower()
        # GPU reservation MUST be released!
        assert (await svc2.get_capacity()).freeGpuCount == 1
    finally:
        await svc2.stop()
        db2.close()


async def test_service_restarted_mid_job_preserves_running_job(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    db1 = StateDB(tmp_config.db_path)
    svc1 = RigpodService(tmp_config, db1, fake_runtime, fake_gpu)
    await svc1.start()

    pod = await svc1.create_pod(
        CreatePodRequest(
            name="mid-job",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    pod = await _wait_running(svc1, pod.podId)
    proc = await svc1.start_process(
        pod.podId,
        StartProcessRequest(name="gpu-train", command=["python3", "train.py"]),
    )
    assert proc.status == ProcessStatus.RUNNING

    # Restart rigpod service while container and GPU job continue running
    await svc1.stop()
    db1.close()

    db2 = StateDB(tmp_config.db_path)
    svc2 = RigpodService(tmp_config, db2, fake_runtime, fake_gpu)
    await svc2.start()
    try:
        pod_after = await svc2.get_pod(pod.podId)
        assert pod_after.status == PodStatus.RUNNING
        assert (await svc2.get_capacity()).freeGpuCount == 0

        proc_after = await svc2.get_process(pod.podId, proc.processId)
        assert proc_after.status == ProcessStatus.RUNNING
        assert proc_after.pid == proc.pid

        # Job finishes after restart -> get_process reports COMPLETED + output
        assert pod_after.containerId is not None
        fp = next(iter(fake_runtime.containers[pod_after.containerId].processes.values()))
        fp.output += "training finished: acc=0.99\n"
        fp.alive = False
        fp.exit_code = 0

        proc_done = await svc2.get_process(pod.podId, proc.processId)
        assert proc_done.status == ProcessStatus.COMPLETED
        assert proc_done.exitCode == 0
        assert "acc=0.99" in (proc_done.outputTail or "")
    finally:
        await svc2.stop()
        db2.close()


async def test_container_deleted_behind_rigpods_back(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod = await service.create_pod(
        CreatePodRequest(
            name="vanished",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    pod = await _wait_running(service, pod.podId)
    proc = await service.start_process(
        pod.podId, StartProcessRequest(command=["sleep", "100"])
    )
    assert pod.containerId is not None

    # Someone runs `docker rm -f` outside rigpod
    fake_runtime.containers.pop(pod.containerId)

    await service.reconcile_once()

    reconciled = await service.get_pod(pod.podId)
    assert reconciled.status == PodStatus.EXITED
    assert reconciled.containerId is None
    assert (await service.get_capacity()).freeGpuCount == 1

    proc_after = await service.get_process(pod.podId, proc.processId)
    assert proc_after.status == ProcessStatus.INTERRUPTED

    # start-pod refuses without recreateIfMissing=True
    with pytest.raises(ConflictError) as exc_info:
        await service.start_pod(pod.podId, StartPodRequest(recreateIfMissing=False))
    assert exc_info.value.details.get("requiresRecreate") is True

    # start-pod succeeds when explicit consent is given
    recreated = await service.start_pod(
        pod.podId, StartPodRequest(recreateIfMissing=True)
    )
    assert recreated.status == PodStatus.RUNNING
    assert recreated.containerId is not None
    assert recreated.containerId != pod.containerId


async def test_hostile_symlink_in_workspace_does_not_delete_host_file(
    service: RigpodService, tmp_path: Path
):
    host_secret = tmp_path / "sensitive-host-file.txt"
    host_secret.write_text("DO NOT DELETE", encoding="utf-8")

    pod = await service.create_pod(
        CreatePodRequest(
            name="symlink-test",
            image="ubuntu:22.04",
            gpuCount=0,
            keepAlive=True,
        )
    )
    pod = await _wait_running(service, pod.podId)

    # Pod creates a hostile symlink inside /workspace pointing outside
    ws = Path(pod.workspacePath)
    evil_link = ws / "evil-link"
    evil_link.symlink_to(host_secret)

    # Workspace size check and cleanup must NOT follow or delete host_secret
    fetched = await service.get_pod(pod.podId, include_workspace_size=True)
    assert fetched.workspaceSizeBytes == 0

    deleted = await service.delete_pod(pod.podId)
    assert deleted.deletedWorkspace is True
    assert not ws.exists()
    assert host_secret.exists()
    assert host_secret.read_text(encoding="utf-8") == "DO NOT DELETE"


async def test_reconciler_never_touches_unmanaged_containers(
    service: RigpodService, fake_runtime: FakeRuntime
):
    # Insert a user's unrelated container without rigpod.managed=true
    unmanaged_spec = ContainerSpec(
        pod_id="not-rigpod",
        container_name="my-postgres",
        image="postgres:16",
        gpu_uuids=[],
        use_cdi=False,
        workspace_host_path="/tmp/none",
        workdir="/",
        shm_size_mb=64,
        memory_limit_mb=None,
        cpu_count=None,
        pids_limit=100,
        log_max_size="10m",
        log_max_file="1",
        no_new_privileges=False,
        command=None,
        keep_alive=False,
        env={},
        ports_spec=[],
        port_bind_address="127.0.0.1",
    )
    fake_runtime.containers["unmanaged-123"] = FakeContainer(
        spec=unmanaged_spec, container_id="unmanaged-123", managed=False
    )

    await service.reconcile_once()
    assert "unmanaged-123" in fake_runtime.containers
    assert fake_runtime.containers["unmanaged-123"].running is True


async def test_reconcile_does_not_race_with_in_flight_delete(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod = await service.create_pod(
        CreatePodRequest(
            name="race-del",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    pod = await _wait_running(service, pod.podId)
    orig_remove = fake_runtime.remove_container
    loop = asyncio.get_running_loop()

    def _remove_and_trigger_reconcile(cid: str, force: bool = True) -> bool:
        removed = orig_remove(cid, force)
        # Simulate Docker event firing reconcile_once mid-delete
        fut = asyncio.run_coroutine_threadsafe(service.reconcile_once(), loop)
        fut.result(timeout=2.0)
        return removed

    fake_runtime.remove_container = _remove_and_trigger_reconcile  # type: ignore[method-assign]
    deleted = await service.delete_pod(pod.podId)
    assert deleted.deletedContainer is True
    assert len(deleted.releasedGpuIds) == 1

