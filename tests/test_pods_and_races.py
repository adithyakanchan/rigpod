"""Tests for pod lifecycle, GPU reservation races, idempotency, and warnings."""

from __future__ import annotations

import asyncio
import threading

import pytest

from rigpod.errors import ConflictError, InsufficientResourcesError
from rigpod.gpu import RawGpuInfo
from rigpod.models import (
    CreatePodRequest,
    ExternalGpuProcess,
    PodStatus,
    StartPodRequest,
    StopPodRequest,
)
from rigpod.service import RigpodService
from tests.fake_runtime import FakeGpuProvider, FakeRuntime


async def _wait_for_status(
    service: RigpodService, pod_id: str, target: PodStatus, timeout: float = 3.0
):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        pod = await service.get_pod(pod_id)
        if pod.status == target:
            return pod
        await asyncio.sleep(0.02)
    return await service.get_pod(pod_id)


async def test_create_stop_start_delete_gpu_pod(
    service: RigpodService, fake_runtime: FakeRuntime
):
    cap = await service.get_capacity()
    assert cap.totalGpuCount == 1
    assert cap.freeGpuCount == 1
    assert cap.cdiAvailable is True

    pod = await service.create_pod(
        CreatePodRequest(
            name="train-1",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
            ports=["8888/http"],
            env={"WANDB_API_KEY": "secret-123"},
        )
    )
    assert pod.status == PodStatus.PROVISIONING
    assert pod.env == {"WANDB_API_KEY": "***REDACTED***"}
    assert len(pod.assignedGpuIds) == 1

    # Wait for background provisioning to reach RUNNING
    pod = await _wait_for_status(service, pod.podId, PodStatus.RUNNING)
    assert pod.status == PodStatus.RUNNING
    assert pod.gpuHealthy is True
    assert pod.containerId is not None
    assert len(pod.ports) == 1
    assert pod.ports[0].hostUrl and pod.ports[0].hostUrl.startswith("http://127.0.0.1:")
    assert pod.ports[0].sshTunnelCommand and "ssh -N -L" in pod.ports[0].sshTunnelCommand

    # Capacity now shows 0 free GPUs
    cap2 = await service.get_capacity()
    assert cap2.freeGpuCount == 0
    assert cap2.gpus[0].allocatedPodId == pod.podId

    # Stop pod: releases GPU, preserves container disk
    stopped = await service.stop_pod(pod.podId, StopPodRequest())
    assert stopped.status == PodStatus.EXITED
    assert stopped.containerId == pod.containerId
    cap3 = await service.get_capacity()
    assert cap3.freeGpuCount == 1

    # Start pod again: reuses existing container & reacquires GPU
    restarted = await service.start_pod(pod.podId, StartPodRequest())
    assert restarted.status == PodStatus.RUNNING
    assert restarted.containerId == pod.containerId
    assert restarted.gpuHealthy is True

    # Delete pod: removes container, workspace, releases GPU
    deleted = await service.delete_pod(pod.podId)
    assert deleted.deletedContainer is True
    assert deleted.deletedWorkspace is True
    assert len(deleted.releasedGpuIds) == 1
    assert (await service.get_capacity()).freeGpuCount == 1
    assert await service.list_pods() == []


async def test_two_creates_racing_for_one_gpu(service: RigpodService):
    req1 = CreatePodRequest(
        name="racer-1",
        image="nvidia/cuda:12.4.1-base-ubuntu22.04",
        gpuCount=1,
        keepAlive=True,
    )
    req2 = CreatePodRequest(
        name="racer-2",
        image="nvidia/cuda:12.4.1-base-ubuntu22.04",
        gpuCount=1,
        keepAlive=True,
    )

    results = await asyncio.gather(
        service.create_pod(req1),
        service.create_pod(req2),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, Exception)]
    errors = [r for r in results if isinstance(r, Exception)]

    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], InsufficientResourcesError)

    winner = await _wait_for_status(service, successes[0].podId, PodStatus.RUNNING)
    assert winner.status == PodStatus.RUNNING


async def test_duplicate_request_key_idempotency(service: RigpodService):
    req = CreatePodRequest(
        name="idem-pod",
        image="nvidia/cuda:12.4.1-base-ubuntu22.04",
        gpuCount=1,
        keepAlive=True,
        requestKey="req-abc-123",
    )
    p1 = await service.create_pod(req)
    p2 = await service.create_pod(req)
    assert p1.podId == p2.podId

    # Different parameters with the same requestKey -> ConflictError
    req_diff = CreatePodRequest(
        name="idem-pod-other",
        image="nvidia/cuda:12.4.1-base-ubuntu22.04",
        gpuCount=1,
        keepAlive=True,
        requestKey="req-abc-123",
    )
    with pytest.raises(ConflictError):
        await service.create_pod(req_diff)


async def test_pull_progress_visible_in_get_pod(
    service: RigpodService, fake_runtime: FakeRuntime
):
    gate = threading.Event()
    fake_runtime.pull_gate = gate

    pod = await service.create_pod(
        CreatePodRequest(
            name="pull-test",
            image="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
            gpuCount=0,
            keepAlive=True,
        )
    )
    # Wait briefly for pull callback to fire
    await asyncio.sleep(0.05)
    mid = await service.get_pod(pod.podId)
    assert mid.status == PodStatus.PROVISIONING
    assert mid.pullProgress is not None
    assert mid.pullProgress.status == "pulling"
    assert mid.pullProgress.percent == 50.0

    gate.set()
    done = await _wait_for_status(service, pod.podId, PodStatus.RUNNING)
    assert done.status == PodStatus.RUNNING
    assert done.pullProgress is not None
    assert done.pullProgress.status == "complete"


async def test_gpu_health_probe_failure_reported(
    service: RigpodService, fake_runtime: FakeRuntime
):
    fake_runtime.gpu_probe_ok = False
    fake_runtime.gpu_probe_detail = "nvidia-smi returned exit 1"

    pod = await service.create_pod(
        CreatePodRequest(
            name="unhealthy-gpu",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    pod = await _wait_for_status(service, pod.podId, PodStatus.RUNNING)
    assert pod.gpuHealthy is False
    assert "nvidia-smi" in (pod.gpuHealthDetail or "")


async def test_external_gpu_vram_warning_and_low_disk_rejection(
    service: RigpodService, fake_gpu: FakeGpuProvider
):
    fake_gpu.gpus = [
        RawGpuInfo(
            index=0,
            uuid="GPU-11111111-1111-1111-1111-111111111111",
            name="NVIDIA GeForce RTX 3090",
            memory_total_mb=24576,
            memory_used_mb=8192,
            memory_free_mb=16384,
            external_processes=[ExternalGpuProcess(pid=4242, usedMemoryMb=8192)],
            cdi_available=True,
        )
    ]
    pod = await service.create_pod(
        CreatePodRequest(
            name="warn-pod",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    assert len(pod.warnings) == 1
    assert "external process" in pod.warnings[0]
    await _wait_for_status(service, pod.podId, PodStatus.RUNNING)
    await service.delete_pod(pod.podId)

    # Low disk space rejected before provisioning
    fake_gpu.free_disk_gb = 1.0
    with pytest.raises(InsufficientResourcesError):
        await service.create_pod(
            CreatePodRequest(
                name="low-disk",
                image="ubuntu:22.04",
                gpuCount=0,
                keepAlive=True,
            )
        )


async def test_shm_default_capped_at_half_ram(
    service: RigpodService, fake_gpu: FakeGpuProvider
):
    # Host with only 4 GB RAM -> 8 GB default shm capped at 2 GB (2048 MB)
    fake_gpu.mem_total_mb = 4096
    pod = await service.create_pod(
        CreatePodRequest(
            name="small-ram",
            image="ubuntu:22.04",
            gpuCount=0,
            keepAlive=True,
        )
    )
    assert pod.shmSizeMb == 2048
