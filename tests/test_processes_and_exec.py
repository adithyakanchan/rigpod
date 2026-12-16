"""Tests for exec-pod, long-running processes, TERM-ignoring jobs, and PID reuse protection."""

from __future__ import annotations

import asyncio

import pytest

from rigpod.errors import ConflictError
from rigpod.models import (
    CreatePodRequest,
    ExecPodRequest,
    PodStatus,
    ProcessStatus,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
)
from rigpod.service import RigpodService
from tests.fake_runtime import FakeRuntime


async def _create_running_pod(service: RigpodService, name: str = "proc-pod") -> str:
    pod = await service.create_pod(
        CreatePodRequest(
            name=name,
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    for _ in range(100):
        cur = await service.get_pod(pod.podId)
        if cur.status == PodStatus.RUNNING:
            return cur.podId
        await asyncio.sleep(0.02)
    raise AssertionError("Pod did not reach RUNNING")


async def test_exec_pod_success_and_timeout(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod_id = await _create_running_pod(service)
    res = await service.exec_pod(
        pod_id, ExecPodRequest(command=["python3", "--version"], timeoutSeconds=10)
    )
    assert res.exitCode == 0
    assert res.timedOut is False
    assert "python3 --version" in res.output

    # Simulated timeout kills process group and sets timedOut=True
    fake_runtime.exec_times_out = True
    res_to = await service.exec_pod(
        pod_id, ExecPodRequest(command=["sleep", "999"], timeoutSeconds=2)
    )
    assert res_to.timedOut is True
    assert res_to.exitCode is None


async def test_process_lifecycle_completion_and_logs(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod_id = await _create_running_pod(service)
    pod = await service.get_pod(pod_id)
    assert pod.containerId is not None

    proc = await service.start_process(
        pod_id,
        StartProcessRequest(
            name="train",
            command=["python3", "/workspace/train.py"],
        ),
    )
    assert proc.status == ProcessStatus.RUNNING
    assert proc.pid is not None

    # Simulate job writing output and exiting cleanly
    fc = fake_runtime.containers[pod.containerId]
    fp = next(iter(fc.processes.values()))
    fp.output += "epoch 1 loss=0.42\nepoch 2 loss=0.11\n"
    fp.alive = False
    fp.exit_code = 0

    inspected = await service.get_process(pod_id, proc.processId)
    assert inspected.status == ProcessStatus.COMPLETED
    assert inspected.exitCode == 0
    assert "epoch 2 loss=0.11" in (inspected.outputTail or "")

    listed = await service.list_processes(pod_id)
    assert len(listed) == 1
    assert listed[0].status == ProcessStatus.COMPLETED


async def test_stop_process_ignoring_term_escalates_to_kill(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod_id = await _create_running_pod(service)
    pod = await service.get_pod(pod_id)
    assert pod.containerId is not None

    proc = await service.start_process(
        pod_id,
        StartProcessRequest(
            name="stubborn",
            command=["sh", "-c", "IGNORE_TERM; sleep 999"],
        ),
    )
    stopped = await service.stop_process(
        pod_id, proc.processId, StopProcessRequest(graceSeconds=1)
    )
    assert stopped.status == ProcessStatus.STOPPED
    assert stopped.signalSent == "TERM+KILL"

    fc = fake_runtime.containers[pod.containerId]
    fp = next(iter(fc.processes.values()))
    assert fp.signals_received == ["TERM", "KILL"]
    assert fp.alive is False


async def test_pid_reuse_mismatch_not_signalled(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod_id = await _create_running_pod(service)
    pod = await service.get_pod(pod_id)
    assert pod.containerId is not None

    proc = await service.start_process(
        pod_id,
        StartProcessRequest(name="reused", command=["python3", "run.py"]),
    )
    # Simulate OS recycling the PID with a different /proc/<pid>/stat starttime
    fc = fake_runtime.containers[pod.containerId]
    fp = next(iter(fc.processes.values()))
    fp.starttime = "999999999"

    stopped = await service.stop_process(
        pod_id, proc.processId, StopProcessRequest(graceSeconds=1)
    )
    assert stopped.signalSent == "PID_MISMATCH"
    assert fp.signals_received == []


async def test_stop_pod_marks_running_processes_interrupted(service: RigpodService):
    pod_id = await _create_running_pod(service)
    proc = await service.start_process(
        pod_id,
        StartProcessRequest(name="long-train", command=["python3", "train.py"]),
    )
    assert proc.status == ProcessStatus.RUNNING

    await service.stop_pod(pod_id, StopPodRequest())

    after = await service.get_process(pod_id, proc.processId)
    assert after.status == ProcessStatus.INTERRUPTED

    with pytest.raises(ConflictError):
        await service.exec_pod(pod_id, ExecPodRequest(command=["echo", "hi"]))
