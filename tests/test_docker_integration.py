"""Real Docker Engine integration tests (CPU pods, runnable in CI on ubuntu-latest).

Run explicitly with:
    RIGPOD_DOCKER_TESTS=1 uv run pytest -m docker -v
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.errors import ConflictError
from rigpod.gpu import NvmlGpuProvider
from rigpod.models import (
    CreatePodRequest,
    CreateSecretRequest,
    CreateVolumeRequest,
    ExecPodRequest,
    PodStatus,
    ProcessStatus,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
    VolumeMountSpec,
)
from rigpod.runtime.docker_rt import DockerRuntime
from rigpod.service import RigpodService

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("RIGPOD_DOCKER_TESTS") != "1",
        reason="Set RIGPOD_DOCKER_TESTS=1 to run real Docker Engine integration tests",
    ),
]

TEST_IMAGE = "alpine:3.20"


async def _wait_status(
    service: RigpodService, pod_id: str, target: PodStatus, timeout: float = 60.0
):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        pod = await service.get_pod(pod_id)
        if pod.status == target:
            return pod
        if pod.status == PodStatus.ERROR:
            raise AssertionError(f"Pod {pod_id} entered ERROR: {pod.error}")
        await asyncio.sleep(0.25)
    raise AssertionError(f"Pod {pod_id} did not reach {target}")


@pytest.fixture
def docker_env():
    root = Path(tempfile.mkdtemp(prefix="rigpod-it-"))
    cfg = RigpodConfig(
        data_root=root / "data",
        socket_path=root / "run" / "rigpod.sock",
        reconcile_interval_seconds=60.0,
        helper_image=TEST_IMAGE,
        min_free_disk_gb=0.5,
    )
    cfg.ensure_dirs()
    yield cfg, root
    shutil.rmtree(root, ignore_errors=True)


async def test_real_docker_cpu_pod_exec_timeout_stop_and_symlink_cleanup(docker_env):
    cfg, root = docker_env
    host_secret = root / "do-not-delete.txt"
    host_secret.write_text("KEEP_ME", encoding="utf-8")

    db = StateDB(cfg.db_path)
    rt = DockerRuntime(helper_image=TEST_IMAGE)
    svc = RigpodService(cfg, db, rt, NvmlGpuProvider())
    await svc.start()
    pod_id = None
    try:
        pod = await svc.create_pod(
            CreatePodRequest(
                name="it-cpu",
                image=TEST_IMAGE,
                gpuCount=0,
                keepAlive=True,
                env={"MY_TOKEN": "secret-val"},
            )
        )
        pod_id = pod.podId
        assert pod.env == {"MY_TOKEN": "***REDACTED***"}
        pod = await _wait_status(svc, pod_id, PodStatus.RUNNING)

        # 1. Confirm NVIDIA_VISIBLE_DEVICES=void & create root-owned file + hostile symlink in /workspace
        res = await svc.exec_pod(
            pod_id,
            ExecPodRequest(
                command=[
                    "sh",
                    "-c",
                    f"echo NVD=$NVIDIA_VISIBLE_DEVICES; mkdir -p /workspace/rootowned && "
                    f"echo hi > /workspace/rootowned/f.txt && ln -s {host_secret} /workspace/evil",
                ]
            ),
        )
        assert res.exitCode == 0
        assert "NVD=void" in res.output

        # 2. Confirm exec-pod timeout kills child process group completely
        to_res = await svc.exec_pod(
            pod_id,
            ExecPodRequest(
                command=["sh", "-c", "sleep 321 & sleep 322 & wait"],
                timeoutSeconds=2,
            ),
        )
        assert to_res.timedOut is True
        chk = await svc.exec_pod(
            pod_id,
            ExecPodRequest(
                command=["sh", "-c", "ps -o args | grep -E 'sleep 32[12]' | grep -v grep | wc -l"]
            ),
        )
        assert chk.output.strip() == "0"

        # 3. Confirm stop-process kills TERM-ignoring job + children via TERM+KILL
        proc = await svc.start_process(
            pod_id,
            StartProcessRequest(
                name="ignorer",
                command=["sh", "-c", "trap '' TERM; sleep 421 & sleep 422 & wait"],
            ),
        )
        await asyncio.sleep(0.5)
        stopped = await svc.stop_process(
            pod_id, proc.processId, StopProcessRequest(graceSeconds=1)
        )
        assert stopped.status == ProcessStatus.STOPPED
        assert stopped.signalSent == "TERM+KILL"
        chk2 = await svc.exec_pod(
            pod_id,
            ExecPodRequest(
                command=["sh", "-c", "ps -o args | grep -E 'sleep 42[12]' | grep -v grep | wc -l"]
            ),
        )
        assert chk2.output.strip() == "0"

        # 4. Stop & restart preserves container disk
        await svc.exec_pod(
            pod_id, ExecPodRequest(command=["sh", "-c", "echo disk-ok > /root/disk.txt"])
        )
        await svc.stop_pod(pod_id, StopPodRequest())
        restarted = await svc.start_pod(pod_id, StartPodRequest())
        assert restarted.status == PodStatus.RUNNING
        disk_chk = await svc.exec_pod(pod_id, ExecPodRequest(command=["cat", "/root/disk.txt"]))
        assert disk_chk.output.strip() == "disk-ok"

        # 5. Delete cleans root-owned /workspace via helper container without touching host_secret
        deleted = await svc.delete_pod(pod_id)
        pod_id = None
        assert deleted.deletedContainer is True
        assert deleted.deletedWorkspace is True
        assert host_secret.exists()
        assert host_secret.read_text(encoding="utf-8") == "KEEP_ME"
    finally:
        if pod_id is not None:
            try:
                await svc.delete_pod(pod_id)
            except Exception:
                pass
        await svc.stop()
        db.close()


async def test_real_docker_service_restart_mid_job_and_shared_volume(docker_env):
    cfg, _root = docker_env
    rt = DockerRuntime(helper_image=TEST_IMAGE)
    gpu_prov = NvmlGpuProvider()

    db1 = StateDB(cfg.db_path)
    svc1 = RigpodService(cfg, db1, rt, gpu_prov)
    await svc1.start()

    pod_id = None
    vol_id = None
    try:
        await svc1.create_secret(CreateSecretRequest(name="IT_SECRET", value="s3cr3t-42"))
        vol = await svc1.create_volume(CreateVolumeRequest(name="it-vol"))
        vol_id = vol.volumeId

        pod = await svc1.create_pod(
            CreatePodRequest(
                name="it-restart-job",
                image=TEST_IMAGE,
                gpuCount=0,
                keepAlive=True,
                secretNames=["IT_SECRET"],
                volumes=[VolumeMountSpec(volumeId=vol_id, mountPath="/data", readOnly=False)],
            )
        )
        pod_id = pod.podId
        pod = await _wait_status(svc1, pod_id, PodStatus.RUNNING)

        # Start a 4-second detached job that writes secret verification to shared volume
        proc = await svc1.start_process(
            pod_id,
            StartProcessRequest(
                name="short-job",
                command=[
                    "sh",
                    "-c",
                    "echo START; sleep 3; printf '%s' \"$IT_SECRET\" > /data/out.txt; echo DONE",
                ],
            ),
        )
        await asyncio.sleep(0.5)
        mid = await svc1.get_process(pod_id, proc.processId)
        assert mid.status == ProcessStatus.RUNNING

        # Stop service 1 while container and detached job are running
        await svc1.stop()
        db1.close()

        # Start fresh service 2 against same SQLite DB
        db2 = StateDB(cfg.db_path)
        svc2 = RigpodService(cfg, db2, rt, gpu_prov)
        await svc2.start()
        try:
            assert (await svc2.get_pod(pod_id)).status == PodStatus.RUNNING

            # Wait for detached job to complete
            for _ in range(40):
                cur = await svc2.get_process(pod_id, proc.processId)
                if cur.status != ProcessStatus.RUNNING:
                    break
                await asyncio.sleep(0.25)
            assert cur.status == ProcessStatus.COMPLETED
            assert cur.exitCode == 0
            assert "DONE" in (cur.outputTail or "")

            # Verify secret was decrypted inside container and persisted to shared volume
            chk = await svc2.exec_pod(pod_id, ExecPodRequest(command=["cat", "/data/out.txt"]))
            assert chk.output.strip() == "s3cr3t-42"

            # Volume cannot be deleted while referenced
            with pytest.raises(ConflictError):
                await svc2.delete_volume(vol_id)

            await svc2.delete_pod(pod_id)
            pod_id = None
            del_vol = await svc2.delete_volume(vol_id)
            vol_id = None
            assert del_vol.deletedDirectory is True
        finally:
            if pod_id:
                try:
                    await svc2.delete_pod(pod_id)
                except Exception:
                    pass
            if vol_id:
                try:
                    await svc2.delete_volume(vol_id)
                except Exception:
                    pass
            await svc2.stop()
            db2.close()
    except Exception:
        await svc1.stop()
        db1.close()
        raise
