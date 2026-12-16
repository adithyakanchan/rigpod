"""Tests for Step 2 features: GPU sharing, FIFO queue, auto-stop, update-pod, SSH/Jupyter, templates, volumes, secrets, registries, and DB migration."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pydantic
import pytest

from rigpod.db import StateDB
from rigpod.errors import ConflictError, InsufficientResourcesError
from rigpod.models import (
    CreatePodRequest,
    CreateRegistryRequest,
    CreateSecretRequest,
    CreateTemplateRequest,
    CreateVolumeRequest,
    PodStatus,
    StopPodRequest,
    UpdatePodRequest,
    VolumeMountSpec,
)
from rigpod.service import RigpodService
from tests.fake_runtime import FakeRuntime


async def _wait_status(
    service: RigpodService, pod_id: str, target: PodStatus, timeout: float = 3.0
):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        pod = await service.get_pod(pod_id)
        if pod.status == target:
            return pod
        await asyncio.sleep(0.02)
    return await service.get_pod(pod_id)


async def test_gpu_sharing_rules(service: RigpodService):
    # Two shared pods co-locate on the single GPU
    p1 = await service.create_pod(
        CreatePodRequest(
            name="shared-1",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            gpuShared=True,
            keepAlive=True,
        )
    )
    p1 = await _wait_status(service, p1.podId, PodStatus.RUNNING)

    p2 = await service.create_pod(
        CreatePodRequest(
            name="shared-2",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            gpuShared=True,
            keepAlive=True,
        )
    )
    assert any("shared" in w.lower() for w in p2.warnings)
    p2 = await _wait_status(service, p2.podId, PodStatus.RUNNING)
    assert p1.assignedGpuIds == p2.assignedGpuIds

    cap = await service.get_capacity()
    assert cap.gpus[0].sharingMode == "shared"
    assert set(cap.gpus[0].allocatedPodIds) == {p1.podId, p2.podId}

    # Exclusive pod cannot share a GPU held by shared pods
    with pytest.raises(InsufficientResourcesError):
        await service.create_pod(
            CreatePodRequest(
                name="exclusive-blocked",
                image="nvidia/cuda:12.4.1-base-ubuntu22.04",
                gpuCount=1,
                gpuShared=False,
                keepAlive=True,
            )
        )

    await service.delete_pod(p1.podId)
    await service.delete_pod(p2.podId)

    # Exclusive pod blocks shared pod too
    ex = await service.create_pod(
        CreatePodRequest(
            name="exclusive-1",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            gpuShared=False,
            keepAlive=True,
        )
    )
    await _wait_status(service, ex.podId, PodStatus.RUNNING)
    with pytest.raises(InsufficientResourcesError):
        await service.create_pod(
            CreatePodRequest(
                name="shared-blocked",
                image="nvidia/cuda:12.4.1-base-ubuntu22.04",
                gpuCount=1,
                gpuShared=True,
                keepAlive=True,
            )
        )


async def test_fifo_gpu_queue_promotes_on_stop_and_delete(service: RigpodService):
    p1 = await service.create_pod(
        CreatePodRequest(
            name="holder",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    p1 = await _wait_status(service, p1.podId, PodStatus.RUNNING)

    # Enqueue two pods in FIFO order
    q1 = await service.create_pod(
        CreatePodRequest(
            name="queued-1",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            queueIfBusy=True,
            keepAlive=True,
        )
    )
    q2 = await service.create_pod(
        CreatePodRequest(
            name="queued-2",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            queueIfBusy=True,
            keepAlive=True,
        )
    )
    assert q1.status == PodStatus.QUEUED
    assert q2.status == PodStatus.QUEUED
    assert (await service.get_pod(q1.podId)).queuePosition == 1
    assert (await service.get_pod(q2.podId)).queuePosition == 2
    assert (await service.get_capacity()).queuedPodCount == 2

    # Stopping holder promotes q1 automatically; q2 becomes position 1
    await service.stop_pod(p1.podId, StopPodRequest())
    q1_running = await _wait_status(service, q1.podId, PodStatus.RUNNING)
    assert q1_running.status == PodStatus.RUNNING
    assert (await service.get_pod(q2.podId)).status == PodStatus.QUEUED
    assert (await service.get_pod(q2.podId)).queuePosition == 1

    # Deleting q1 promotes q2 automatically
    await service.delete_pod(q1.podId)
    q2_running = await _wait_status(service, q2.podId, PodStatus.RUNNING)
    assert q2_running.status == PodStatus.RUNNING
    assert (await service.get_capacity()).queuedPodCount == 0


async def test_timed_auto_stop_and_queue_promotion(service: RigpodService):
    p1 = await service.create_pod(
        CreatePodRequest(
            name="timed-pod",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            autoStopAfterMinutes=30,
            keepAlive=True,
        )
    )
    p1 = await _wait_status(service, p1.podId, PodStatus.RUNNING)
    assert p1.autoStopAt is not None

    q1 = await service.create_pod(
        CreatePodRequest(
            name="waiting-after-autostop",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            queueIfBusy=True,
            keepAlive=True,
        )
    )
    assert q1.status == PodStatus.QUEUED

    # Simulate autoStopAt deadline passing
    past = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    service.db.update_pod(p1.podId, auto_stop_at=past)
    await service.reconcile_once()

    p1_after = await service.get_pod(p1.podId)
    assert p1_after.status == PodStatus.EXITED
    assert p1_after.autoStopped is True

    # Queued pod gets promoted immediately when auto-stop releases the GPU!
    q1_after = await _wait_status(service, q1.podId, PodStatus.RUNNING)
    assert q1_after.status == PodStatus.RUNNING


async def test_update_pod_live_and_recreate(service: RigpodService):
    pod = await service.create_pod(
        CreatePodRequest(
            name="orig-name",
            image="ubuntu:22.04",
            gpuCount=0,
            keepAlive=True,
            env={"A": "1"},
        )
    )
    pod = await _wait_status(service, pod.podId, PodStatus.RUNNING)
    orig_cid = pod.containerId

    # Live update (name + autoStop) keeps exact same container
    live = await service.update_pod(
        pod.podId, UpdatePodRequest(name="renamed-pod", autoStopAfterMinutes=45)
    )
    assert live.name == "renamed-pod"
    assert live.autoStopAt is not None
    assert live.containerId == orig_cid

    # Container-spec change refuses without recreate=True
    with pytest.raises(ConflictError) as exc_info:
        await service.update_pod(
            pod.podId, UpdatePodRequest(env={"A": "2", "B": "3"}, recreate=False)
        )
    assert exc_info.value.details.get("requiresRecreate") is True

    # With recreate=True, container is replaced and running with updated env
    recreated = await service.update_pod(
        pod.podId, UpdatePodRequest(env={"A": "2", "B": "3"}, recreate=True)
    )
    assert recreated.status == PodStatus.RUNNING
    assert recreated.containerId != orig_cid
    assert recreated.env == {"A": "***REDACTED***", "B": "***REDACTED***"}


async def test_ssh_and_jupyter_flags_and_validation(
    service: RigpodService, fake_runtime: FakeRuntime
):
    valid_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyDataForRigpodTesting123456 test@host"

    # Malformed / injection sshPublicKey rejected
    with pytest.raises(pydantic.ValidationError):
        CreatePodRequest(
            name="bad-ssh",
            image="ubuntu:22.04",
            gpuCount=0,
            enableSsh=True,
            sshPublicKey='command="evil" ssh-ed25519 AAAA',
        )
    with pytest.raises(pydantic.ValidationError):
        CreatePodRequest(
            name="bad-ssh-newline",
            image="ubuntu:22.04",
            gpuCount=0,
            enableSsh=True,
            sshPublicKey=valid_key + "\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIsecondkey123456",
        )

    pod = await service.create_pod(
        CreatePodRequest(
            name="dev-box",
            image="ubuntu:22.04",
            gpuCount=0,
            keepAlive=True,
            enableSsh=True,
            sshPublicKey=valid_key,
            enableJupyter=True,
        )
    )
    pod = await _wait_status(service, pod.podId, PodStatus.RUNNING)
    assert pod.accessInfo is not None
    assert pod.accessInfo.sshReady is True
    assert pod.accessInfo.sshCommand and "ssh -p" in pod.accessInfo.sshCommand
    assert pod.accessInfo.sshJumpCommand and "ssh -J gpu" in pod.accessInfo.sshJumpCommand
    assert pod.accessInfo.jupyterReady is True
    assert pod.accessInfo.jupyterUrl and "token" not in pod.accessInfo.jupyterUrl
    assert pod.accessInfo.jupyterTunnelCommand and "ssh -N -L" in pod.accessInfo.jupyterTunnelCommand
    assert len(fake_runtime.ssh_calls) == 1
    assert len(fake_runtime.jupyter_calls) == 1

    # Missing sshd / jupyter produces warnings without failing pod startup
    fake_runtime.ssh_available = False
    fake_runtime.jupyter_available = False
    pod2 = await service.create_pod(
        CreatePodRequest(
            name="no-daemons",
            image="ubuntu:22.04",
            gpuCount=0,
            keepAlive=True,
            enableSsh=True,
            sshPublicKey=valid_key,
            enableJupyter=True,
        )
    )
    pod2 = await _wait_status(service, pod2.podId, PodStatus.RUNNING)
    assert pod2.status == PodStatus.RUNNING
    assert pod2.accessInfo is not None
    assert pod2.accessInfo.sshReady is False
    assert pod2.accessInfo.jupyterReady is False
    assert len(pod2.warnings) >= 2


async def test_templates_shared_volumes_secrets_and_registries(
    service: RigpodService, fake_runtime: FakeRuntime
):
    # 1. Secret encrypted at rest; master key 0600; never returned in reads
    sec = await service.create_secret(
        CreateSecretRequest(name="HF_TOKEN", value="hf_super_secret_value", description="HF")
    )
    assert sec.name == "HF_TOKEN"
    key_mode = stat.S_IMODE(os.stat(service.config.master_key_path).st_mode)
    assert key_mode == 0o600
    raw_row = service.db.get_secret("HF_TOKEN")
    assert "hf_super_secret_value" not in raw_row["encrypted_value"]
    assert [s.name for s in await service.list_secrets()] == ["HF_TOKEN"]

    # 2. Private registry encrypted at rest; never returns password
    reg = await service.create_registry(
        CreateRegistryRequest(
            name="my-ghcr",
            server="ghcr.io",
            username="octocat",
            password="ghp_secret_token",
        )
    )
    assert reg.server == "ghcr.io"
    assert not hasattr(reg, "password")
    assert len(await service.list_registries()) == 1

    # 3. Shared volume + forbidden mount path check
    with pytest.raises(pydantic.ValidationError):
        VolumeMountSpec(volumeId="v1", mountPath="/etc")
    with pytest.raises(pydantic.ValidationError):
        VolumeMountSpec(volumeId="v1", mountPath="/workspace")

    vol = await service.create_volume(
        CreateVolumeRequest(name="datasets", description="Shared datasets")
    )
    assert Path(vol.hostPath).is_dir()

    # 4. Template referencing secret & registry (env redacted on read)
    tmpl = await service.create_template(
        CreateTemplateRequest(
            name="pytorch-private",
            image="ghcr.io/myorg/custom-pytorch:v1",
            gpuCount=1,
            keepAlive=True,
            env={"TRAIN_ENV": "prod-secret"},
            secretNames=["HF_TOKEN"],
            registryId="my-ghcr",
            autoStopAfterMinutes=90,
        )
    )
    assert tmpl.env == {"TRAIN_ENV": "***REDACTED***"}

    # 5. Create pod from template + shared volume
    pod = await service.create_pod(
        CreatePodRequest(
            name="from-template",
            templateId="pytorch-private",
            volumes=[VolumeMountSpec(volumeId="datasets", mountPath="/data", readOnly=False)],
        )
    )
    pod = await _wait_status(service, pod.podId, PodStatus.RUNNING)
    assert pod.templateId == tmpl.templateId
    assert pod.registryId == reg.registryId
    assert pod.env["HF_TOKEN"] == "***REDACTED***"
    assert pod.env["TRAIN_ENV"] == "***REDACTED***"

    # Verify private registry auth_config was passed to pull_image
    assert len(fake_runtime.pull_auth_configs) == 1
    pulled_img, auth_cfg = fake_runtime.pull_auth_configs[0]
    assert pulled_img == "ghcr.io/myorg/custom-pytorch:v1"
    assert auth_cfg == {"username": "octocat", "password": "ghp_secret_token"}

    # Verify decrypted secret + shared volume bind reached ContainerSpec
    spec = fake_runtime.created_specs[-1]
    assert spec.env["HF_TOKEN"] == "hf_super_secret_value"
    assert spec.env["TRAIN_ENV"] == "prod-secret"
    assert len(spec.shared_volumes) == 1
    assert spec.shared_volumes[0].container_path == "/data"
    assert spec.shared_volumes[0].host_path == vol.hostPath

    # Volume cannot be deleted while referenced by pod
    with pytest.raises(ConflictError):
        await service.delete_volume("datasets")

    # Delete pod -> volume still exists -> now delete volume succeeds
    await service.delete_pod(pod.podId)
    assert Path(vol.hostPath).is_dir()
    del_vol = await service.delete_volume("datasets")
    assert del_vol.deletedDirectory is True
    assert not Path(vol.hostPath).exists()

    await service.delete_template("pytorch-private")
    await service.delete_secret("HF_TOKEN")
    await service.delete_registry("my-ghcr")


def test_step1_to_step2_sqlite_schema_migration(tmp_path: Path):
    """Opening an existing Step 1 SQLite DB transparently migrates pods & gpu_reservations."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE pods (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
            gpu_count INTEGER NOT NULL, assigned_gpu_ids_json TEXT NOT NULL DEFAULT '[]',
            gpu_healthy INTEGER, gpu_health_detail TEXT, container_id TEXT, container_name TEXT,
            container_started_at TEXT, workdir TEXT NOT NULL DEFAULT '/workspace',
            workspace_path TEXT NOT NULL, shm_size_mb INTEGER NOT NULL, memory_limit_mb INTEGER,
            cpu_count REAL, keep_alive INTEGER NOT NULL DEFAULT 0, command_json TEXT,
            env_json TEXT NOT NULL DEFAULT '{}', ports_spec_json TEXT NOT NULL DEFAULT '[]',
            ports_bound_json TEXT NOT NULL DEFAULT '[]', pull_progress_json TEXT,
            warnings_json TEXT NOT NULL DEFAULT '[]', error TEXT, exit_code INTEGER,
            request_key TEXT UNIQUE, request_fingerprint TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, started_at TEXT, stopped_at TEXT
        );
        CREATE TABLE gpu_reservations (
            gpu_uuid TEXT PRIMARY KEY, pod_id TEXT NOT NULL, reserved_at TEXT NOT NULL
        );
        INSERT INTO pods (id, name, image, status, gpu_count, assigned_gpu_ids_json, workspace_path, shm_size_mb, created_at, updated_at)
        VALUES ('pod-legacy', 'old', 'ubuntu:22.04', 'RUNNING', 1, '["GPU-1"]', '/tmp/ws', 1024, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO gpu_reservations (gpu_uuid, pod_id, reserved_at)
        VALUES ('GPU-1', 'pod-legacy', '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    # Open with Step 2 StateDB -> must migrate cleanly without losing existing pod or reservation
    db = StateDB(db_path)
    try:
        pod = db.get_pod("pod-legacy")
        assert pod["gpu_shared"] == 0
        assert pod["volumes_json"] == "[]"
        allocs = db.get_gpu_allocations()
        assert allocs == {"GPU-1": [("pod", "pod-legacy", False)]}
    finally:
        db.close()

    # Re-opening the migrated DB must be completely idempotent
    db2 = StateDB(db_path)
    try:
        assert db2.get_gpu_allocations() == {"GPU-1": [("pod", "pod-legacy", False)]}
    finally:
        db2.close()
