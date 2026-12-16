"""Comprehensive tests for Step 4 Local Serverless (Phases 4.1, 4.2, and 4.3)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pydantic
import pytest

from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.errors import ConflictError, ValidationError
from rigpod.gpu import RawGpuInfo
from rigpod.models import (
    CreateEndpointRequest,
    CreatePodRequest,
    CreateRegistryRequest,
    CreateSecretRequest,
    CreateVolumeRequest,
    EndpointStatus,
    JobStatus,
    PodStatus,
    RunJobRequest,
    StartPodRequest,
    StopPodRequest,
    UpdateEndpointRequest,
    VolumeMountSpec,
    WorkerMode,
    WorkerStatus,
)
from rigpod.service import RigpodService
from rigpod.worker_callback import create_worker_callback_app
from tests.fake_runtime import FakeGpuProvider, FakeRuntime


async def _wait_pod_status(service: RigpodService, pod_id: str, target: PodStatus):
    for _ in range(100):
        pod = await service.get_pod(pod_id)
        if pod.status == target:
            return pod
        await asyncio.sleep(0.02)
    return await service.get_pod(pod_id)


async def _wait_worker_count(service: RigpodService, endpoint_id: str, expected: int):
    for _ in range(100):
        ep = await service.serverless.get_endpoint(endpoint_id)
        if len(ep.workers) == expected:
            return ep
        await asyncio.sleep(0.02)
    return await service.serverless.get_endpoint(endpoint_id)


# ------------------------------------------------------------------
# Phase 4.1: Migration & Step 2 queued-container GPU regression
# ------------------------------------------------------------------


def test_step2_to_step4_migration_with_backup_and_reopen(tmp_path: Path):
    """Opening a populated Step 2 DB creates a backup, migrates exclusive + shared rows, and reopens cleanly."""
    db_path = tmp_path / "step2.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE pods (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
            gpu_count INTEGER NOT NULL, gpu_shared INTEGER NOT NULL DEFAULT 0,
            assigned_gpu_ids_json TEXT NOT NULL DEFAULT '[]', gpu_healthy INTEGER, gpu_health_detail TEXT,
            queued_at TEXT, container_id TEXT, container_name TEXT, container_started_at TEXT,
            workdir TEXT NOT NULL DEFAULT '/workspace', workspace_path TEXT NOT NULL,
            shm_size_mb INTEGER NOT NULL, memory_limit_mb INTEGER, cpu_count REAL,
            keep_alive INTEGER NOT NULL DEFAULT 0, command_json TEXT, env_json TEXT NOT NULL DEFAULT '{}',
            ports_spec_json TEXT NOT NULL DEFAULT '[]', ports_bound_json TEXT NOT NULL DEFAULT '[]',
            enable_ssh INTEGER NOT NULL DEFAULT 0, ssh_public_key TEXT, enable_jupyter INTEGER NOT NULL DEFAULT 0,
            jupyter_token TEXT, access_info_json TEXT, auto_stop_minutes INTEGER, auto_stop_at TEXT,
            auto_stopped INTEGER NOT NULL DEFAULT 0, volumes_json TEXT NOT NULL DEFAULT '[]',
            secret_names_json TEXT NOT NULL DEFAULT '[]', registry_id TEXT, template_id TEXT,
            pull_progress_json TEXT, warnings_json TEXT NOT NULL DEFAULT '[]', error TEXT, exit_code INTEGER,
            request_key TEXT UNIQUE, request_fingerprint TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, started_at TEXT, stopped_at TEXT
        );
        CREATE TABLE gpu_reservations (
            gpu_uuid TEXT NOT NULL, pod_id TEXT NOT NULL, shared INTEGER NOT NULL DEFAULT 0,
            reserved_at TEXT NOT NULL, PRIMARY KEY (gpu_uuid, pod_id)
        );
        CREATE INDEX idx_gpu_res_pod_id ON gpu_reservations(pod_id);
        INSERT INTO pods (id, name, image, status, gpu_count, gpu_shared, assigned_gpu_ids_json, workspace_path, shm_size_mb, created_at, updated_at)
        VALUES
          ('pod-excl', 'e', 'ubuntu:22.04', 'RUNNING', 1, 0, '["GPU-A"]', '/tmp/a', 1024, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'),
          ('pod-sh1', 's1', 'ubuntu:22.04', 'RUNNING', 1, 1, '["GPU-B"]', '/tmp/b1', 1024, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'),
          ('pod-sh2', 's2', 'ubuntu:22.04', 'RUNNING', 1, 1, '["GPU-B"]', '/tmp/b2', 1024, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO gpu_reservations (gpu_uuid, pod_id, shared, reserved_at)
        VALUES
          ('GPU-A', 'pod-excl', 0, '2026-01-01T00:00:00Z'),
          ('GPU-B', 'pod-sh1', 1, '2026-01-01T00:00:00Z'),
          ('GPU-B', 'pod-sh2', 1, '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    # Open #1: backup + migrate
    db1 = StateDB(db_path)
    try:
        assert (tmp_path / "step2.db.bak-v0").exists()
        allocs = db1.get_gpu_allocations()
        assert allocs["GPU-A"] == [("pod", "pod-excl", False)]
        assert set(allocs["GPU-B"]) == {("pod", "pod-sh1", True), ("pod", "pod-sh2", True)}
    finally:
        db1.close()

    # Open #2: idempotent, no errors
    db2 = StateDB(db_path)
    try:
        assert db2.get_gpu_allocations()["GPU-A"] == [("pod", "pod-excl", False)]
    finally:
        db2.close()


async def test_queued_stopped_pod_never_double_books_different_gpu(tmp_config: RigpodConfig):
    """Regression for Astra's blocker #1: existing container bound to GPU-A must NOT start when only GPU-B is free."""
    gpus = FakeGpuProvider(
        gpus=[
            RawGpuInfo(index=0, uuid="GPU-A", name="RTX 3090", memory_total_mb=24576, memory_used_mb=0, memory_free_mb=24576, cdi_available=True),
            RawGpuInfo(index=1, uuid="GPU-B", name="RTX 3090", memory_total_mb=24576, memory_used_mb=0, memory_free_mb=24576, cdi_available=True),
        ]
    )
    rt = FakeRuntime()
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, rt, gpus, start_callback_server=False)
    await svc.start()
    try:
        # Pod 1 created on GPU-A, then stopped (container remains bound to GPU-A)
        p1 = await svc.create_pod(
            CreatePodRequest(name="p1", image="ubuntu:22.04", gpuCount=1, gpuIds=["GPU-A"], keepAlive=True)
        )
        p1 = await _wait_pod_status(svc, p1.podId, PodStatus.RUNNING)
        await svc.stop_pod(p1.podId, StopPodRequest())

        # Pod 2 takes GPU-A, Pod 3 takes GPU-B -> both GPUs busy
        p2 = await svc.create_pod(
            CreatePodRequest(name="p2", image="ubuntu:22.04", gpuCount=1, gpuIds=["GPU-A"], keepAlive=True)
        )
        p3 = await svc.create_pod(
            CreatePodRequest(name="p3", image="ubuntu:22.04", gpuCount=1, gpuIds=["GPU-B"], keepAlive=True)
        )
        await _wait_pod_status(svc, p2.podId, PodStatus.RUNNING)
        await _wait_pod_status(svc, p3.podId, PodStatus.RUNNING)

        # Queue p1 (bound to GPU-A) while both GPUs busy
        q = await svc.start_pod(p1.podId, StartPodRequest(queueIfBusy=True))
        assert q.status == PodStatus.QUEUED

        # Stop p3 -> GPU-B is now free, but GPU-A is STILL held by p2!
        await svc.stop_pod(p3.podId, StopPodRequest())
        await asyncio.sleep(0.05)

        # p1 MUST remain QUEUED (not promoted onto GPU-B while container is physically bound to GPU-A!)
        p1_now = await svc.get_pod(p1.podId)
        assert p1_now.status == PodStatus.QUEUED

        # Once p2 releases GPU-A, p1 promotes cleanly onto GPU-A!
        await svc.stop_pod(p2.podId, StopPodRequest())
        p1_run = await _wait_pod_status(svc, p1.podId, PodStatus.RUNNING)
        assert p1_run.status == PodStatus.RUNNING
        assert p1_run.assignedGpuIds == ["GPU-A"]
    finally:
        await svc.stop()
        db.close()


# ------------------------------------------------------------------
# Phase 4.2: Validation, WorkerContainerSpec, HTTP Mode, Preemption
# ------------------------------------------------------------------


async def test_worker_validation_and_resource_delete_protection(service: RigpodService):
    # Reserved worker env vars rejected in env and secretNames
    for bad_key in ("RUNPOD_AI_API_KEY", "RUNPOD_WEBHOOK_GET_JOB", "NVIDIA_VISIBLE_DEVICES"):
        with pytest.raises(pydantic.ValidationError):
            CreateEndpointRequest(name="bad-env", image="ubuntu:22.04", env={bad_key: "x"})
        with pytest.raises(pydantic.ValidationError):
            CreateEndpointRequest(name="bad-sec", image="ubuntu:22.04", secretNames=[bad_key])

    # Malformed HTTP paths rejected
    with pytest.raises(pydantic.ValidationError):
        CreateEndpointRequest(name="bad-path", image="ubuntu:22.04", httpInvokePath="http://evil/x")

    # Registry mismatch rejected
    reg = await service.create_registry(
        CreateRegistryRequest(name="ghcr", server="ghcr.io", username="u", password="p")
    )
    with pytest.raises(ValidationError):
        await service.serverless.create_endpoint(
            CreateEndpointRequest(name="bad-reg", image="ubuntu:22.04", registryId=reg.registryId)
        )

    # Volume, secret, and registry cannot be deleted while referenced by a scaled-to-zero endpoint!
    vol = await service.create_volume(CreateVolumeRequest(name="ep-vol"))
    await service.create_secret(CreateSecretRequest(name="MODEL_KEY", value="tok-123"))
    ep = await service.serverless.create_endpoint(
        CreateEndpointRequest(
            name="protected-ep",
            image="ghcr.io/org/worker:v1",
            gpuCount=0,
            minWorkers=0,
            volumes=[VolumeMountSpec(volumeId=vol.volumeId, mountPath="/models")],
            secretNames=["MODEL_KEY"],
            registryId="ghcr",
        )
    )
    with pytest.raises(ConflictError):
        await service.delete_volume(vol.volumeId)
    with pytest.raises(ConflictError):
        await service.delete_secret("MODEL_KEY")
    with pytest.raises(ConflictError):
        await service.delete_registry("ghcr")

    await service.serverless.delete_endpoint(ep.endpointId)
    await service.delete_volume(vol.volumeId)
    await service.delete_secret("MODEL_KEY")
    await service.delete_registry("ghcr")


async def test_http_mode_worker_end_to_end_and_scale_to_zero(
    service: RigpodService, fake_runtime: FakeRuntime
):
    """Real loopback HTTP server simulating a container in `http` worker mode."""
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/invoke":
                out = json.dumps({"echo": body.get("prompt"), "ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

    # Pick an ephemeral loopback port for the fake HTTP worker
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    fake_runtime.worker_container_ip = "127.0.0.1"

    try:
        ep = await service.serverless.create_endpoint(
            CreateEndpointRequest(
                name="http-echo",
                image="ubuntu:22.04",
                workerMode=WorkerMode.HTTP,
                gpuCount=1,
                httpPort=port,
                httpHealthPath="/health",
                httpInvokePath="/invoke",
                minWorkers=0,
                maxWorkers=1,
                idleTimeoutSeconds=1,
            )
        )
        # Submit synchronous job (waitSeconds=10) -> scales 0->1, executes, returns COMPLETED!
        job = await service.serverless.run_job(
            ep.endpointId,
            RunJobRequest(input={"prompt": "hello-http"}, waitSeconds=10),
        )
        assert job.status == JobStatus.COMPLETED
        assert job.output == {"echo": "hello-http", "ok": True}

        # Verify WorkerContainerSpec preserved image defaults (workdir=None, command=None, no_new_privileges=True)
        wspec = fake_runtime.created_worker_specs[-1]
        assert wspec.workdir is None
        assert wspec.command is None
        assert wspec.no_new_privileges is True

        # Wait past idleTimeoutSeconds (1s) and trigger autoscale -> scales back to 0 and frees GPU!
        await asyncio.sleep(1.1)
        await service.serverless.autoscale_once()
        ep_after = await service.serverless.get_endpoint(ep.endpointId)
        assert len(ep_after.workers) == 0
        cap = await service.get_capacity()
        assert cap.freeGpuCount == 1
    finally:
        srv.shutdown()
        srv.server_close()


async def test_idle_worker_preemption_by_pod_and_competing_endpoint(
    service: RigpodService, fake_runtime: FakeRuntime
):
    """Idle scale-to-zero workers are reported as reclaimable and preempted immediately by pods or competing endpoints."""
    ep1 = await service.serverless.create_endpoint(
        CreateEndpointRequest(
            name="ep-model-a",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            workerMode=WorkerMode.SDK,
            gpuCount=1,
            minWorkers=0,
            maxWorkers=1,
            idleTimeoutSeconds=600,
        )
    )
    # Enqueue job so ep1 spawns a worker on the single RTX 3090
    job1 = await service.serverless.run_job(ep1.endpointId, RunJobRequest(input={"x": 1}))
    ep1_state = await _wait_worker_count(service, ep1.endpointId, 1)
    wid1 = ep1_state.workers[0].workerId

    # Simulate worker finishing job1 and becoming IDLE
    cb_app = create_worker_callback_app(service.serverless, enforce_peer_ip=False, long_poll_timeout_seconds=1.0)
    raw_token = fake_runtime.created_worker_specs[-1].env["RUNPOD_AI_API_KEY"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=cb_app), base_url="http://cb") as cb:
        take = await cb.get(
            f"/worker/v2/{ep1.endpointId}/job-take/{wid1}",
            headers={"Authorization": raw_token},
        )
        assert take.status_code == 200
        att_id = take.json()["id"]
        assert att_id != job1.jobId  # Attempt-scoped SDK ID!

        # While BUSY, GPU is NOT reclaimable and a regular pod CANNOT preempt it!
        cap_busy = await service.get_capacity()
        assert cap_busy.freeGpuCount == 0
        assert cap_busy.reclaimableGpuCount == 0

        # Complete job -> worker becomes IDLE -> GPU is now RECLAIMABLE!
        done = await cb.post(
            f"/worker/v2/{ep1.endpointId}/job-done/{wid1}/{att_id}?isStream=false",
            headers={"Authorization": raw_token, "Content-Type": "application/x-www-form-urlencoded"},
            content=json.dumps({"output": {"ans": 42}}),
        )
        assert done.status_code == 200

    cap_idle = await service.get_capacity()
    assert cap_idle.freeGpuCount == 0
    assert cap_idle.reclaimableGpuCount == 1
    assert cap_idle.gpus[0].reclaimable is True

    # Creating a regular GPU pod immediately preempts the idle worker and claims the GPU!
    pod = await service.create_pod(
        CreatePodRequest(
            name="train-pod",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=1,
            keepAlive=True,
        )
    )
    pod = await _wait_pod_status(service, pod.podId, PodStatus.RUNNING)
    assert pod.status == PodStatus.RUNNING
    assert len((await service.serverless.get_endpoint(ep1.endpointId)).workers) == 0

    await service.delete_pod(pod.podId)


# ------------------------------------------------------------------
# Phase 4.3: SDK Callback Protocol, Auth, Streaming, Cancel, Crash Loop, Restart
# ------------------------------------------------------------------


async def test_sdk_callback_auth_streaming_cancel_stale_attempt_and_429(
    service: RigpodService, fake_runtime: FakeRuntime
):
    ep = await service.serverless.create_endpoint(
        CreateEndpointRequest(
            name="sdk-ep",
            image="ubuntu:22.04",
            workerMode=WorkerMode.SDK,
            gpuCount=0,
            minWorkers=0,
            maxWorkers=1,
            maxRetries=1,
        )
    )
    job = await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"n": 1}))
    ep_state = await _wait_worker_count(service, ep.endpointId, 1)
    wid = ep_state.workers[0].workerId
    raw_token = fake_runtime.created_worker_specs[-1].env["RUNPOD_AI_API_KEY"]

    # Check peer-IP enforcement with enforce_peer_ip=True
    cb_strict = create_worker_callback_app(
        service.serverless,
        max_payload_bytes=512,
        enforce_peer_ip=True,
        long_poll_timeout_seconds=0.3,
        stop_poll_timeout_seconds=0.3,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=cb_strict), base_url="http://cb") as cb:
        # Wrong token -> 401
        r_401 = await cb.get(
            f"/worker/v2/{ep.endpointId}/ping/{wid}", headers={"Authorization": "wrong"}
        )
        assert r_401.status_code == 401
        # Valid token from wrong peer IP (ASGITransport client is 127.0.0.1 != 172.30.240.10) -> 403!
        r_403_ip = await cb.get(
            f"/worker/v2/{ep.endpointId}/ping/{wid}", headers={"Authorization": raw_token}
        )
        assert r_403_ip.status_code == 403

    cb_app = create_worker_callback_app(
        service.serverless,
        max_payload_bytes=512,
        enforce_peer_ip=False,
        long_poll_timeout_seconds=0.3,
        stop_poll_timeout_seconds=0.3,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=cb_app), base_url="http://cb") as cb:
        # 1. Job take -> attempt 1
        t1 = await cb.get(
            f"/worker/v2/{ep.endpointId}/job-take/{wid}", headers={"Authorization": raw_token}
        )
        assert t1.status_code == 200
        att1 = t1.json()["id"]

        # 2. Progress update (status=IN_PROGRESS) must NOT complete job
        pr = await cb.post(
            f"/worker/v2/{ep.endpointId}/job-done/{wid}/{att1}?isStream=false",
            headers={"Authorization": raw_token, "Content-Type": "application/x-www-form-urlencoded"},
            content=json.dumps({"status": "IN_PROGRESS", "output": {"pct": 50}}),
        )
        assert pr.status_code == 200
        j_mid = await service.serverless.get_job(ep.endpointId, job.jobId)
        assert j_mid.status == JobStatus.IN_PROGRESS
        assert j_mid.progress == {"pct": 50}

        # 3. Stream chunks + isStream=true empty final output synthesizes chunks!
        for tok in ("hello", " world"):
            sr = await cb.post(
                f"/worker/v2/{ep.endpointId}/job-stream/{wid}/{att1}?isStream=false",
                headers={"Authorization": raw_token, "Content-Type": "application/x-www-form-urlencoded"},
                content=json.dumps({"output": tok}),
            )
            assert sr.status_code == 200

        done = await cb.post(
            f"/worker/v2/{ep.endpointId}/job-done/{wid}/{att1}?isStream=true",
            headers={"Authorization": raw_token, "Content-Type": "application/x-www-form-urlencoded"},
            content=json.dumps({"output": []}),
        )
        assert done.status_code == 200
        j_done = await service.serverless.get_job(ep.endpointId, job.jobId, since_seq=0)
        assert j_done.status == JobStatus.COMPLETED
        assert j_done.output == ["hello", " world"]
        assert j_done.streamChunks and len(j_done.streamChunks) == 2

        # Duplicate job-done on already-terminal job returns 400
        dup_done = await cb.post(
            f"/worker/v2/{ep.endpointId}/job-done/{wid}/{att1}?isStream=false",
            headers={"Authorization": raw_token, "Content-Type": "application/x-www-form-urlencoded"},
            content=json.dumps({"output": "late"}),
        )
        assert dup_done.status_code == 400

        # 4. Cancel job -> job-stop delivers attempt ID, STOPPING lease clears when ping omits it!
        job2 = await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"n": 2}))
        t2 = await cb.get(
            f"/worker/v2/{ep.endpointId}/job-take/{wid}", headers={"Authorization": raw_token}
        )
        att2 = t2.json()["id"]
        c_res = await service.serverless.cancel_job(ep.endpointId, job2.jobId)
        assert c_res.status == JobStatus.CANCELLED

        stop_poll = await cb.get(
            f"/worker/v2/{ep.endpointId}/job-stop/{wid}", headers={"Authorization": raw_token}
        )
        assert stop_poll.status_code == 200
        assert stop_poll.json() == {"jobsToStop": [att2]}

        # Worker is still holding STOPPING lease until ping reports empty job_id!
        assert service.db.count_active_leases_for_worker(wid) == 1
        p_ok = await cb.get(
            f"/worker/v2/{ep.endpointId}/ping/{wid}?job_id=",
            headers={"Authorization": raw_token},
        )
        assert p_ok.status_code == 200
        assert service.db.count_active_leases_for_worker(wid) == 0

        # 5. Oversized output (413) fails job and releases lease server-side!
        job3 = await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"n": 3}))
        t3 = await cb.get(
            f"/worker/v2/{ep.endpointId}/job-take/{wid}", headers={"Authorization": raw_token}
        )
        att3 = t3.json()["id"]
        big = await cb.post(
            f"/worker/v2/{ep.endpointId}/job-done/{wid}/{att3}?isStream=false",
            headers={"Authorization": raw_token},
            content=json.dumps({"output": "X" * 1000}),
        )
        assert big.status_code == 413
        j3 = await service.serverless.get_job(ep.endpointId, job3.jobId)
        assert j3.status == JobStatus.FAILED
        assert service.db.count_active_leases_for_worker(wid) == 0

        # 6. DRAINING worker receives 429 (not 204 hot loop!)
        service.db.update_worker(wid, status=WorkerStatus.DRAINING.value)
        r_429 = await cb.get(
            f"/worker/v2/{ep.endpointId}/job-take/{wid}", headers={"Authorization": raw_token}
        )
        assert r_429.status_code == 429


async def test_unhealthy_fitness_ping_and_crash_loop_marks_endpoint_unhealthy(
    service: RigpodService, fake_runtime: FakeRuntime
):
    ep = await service.serverless.create_endpoint(
        CreateEndpointRequest(
            name="flaky-ep",
            image="ubuntu:22.04",
            workerMode=WorkerMode.SDK,
            gpuCount=0,
            minWorkers=0,
            maxWorkers=1,
        )
    )
    job = await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"a": 1}))
    cb_app = create_worker_callback_app(service.serverless, enforce_peer_ip=False)

    # Simulate 3 consecutive unhealthy fitness check pings
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=cb_app), base_url="http://cb") as cb:
        for i in range(3):
            # Clear backoff so autoscale spawns next attempt immediately
            service.db.update_endpoint(ep.endpointId, backoff_until=None)
            await service.serverless.autoscale_once()
            for _ in range(100):
                ep_cur = await service.serverless.get_endpoint(ep.endpointId)
                if len(ep_cur.workers) == 1 and len(fake_runtime.created_worker_specs) >= i + 1:
                    break
                await asyncio.sleep(0.02)
            wid = ep_cur.workers[0].workerId
            tok = fake_runtime.created_worker_specs[-1].env["RUNPOD_AI_API_KEY"]

            r = await cb.get(
                f"/worker/v2/{ep.endpointId}/ping/{wid}?status=unhealthy&check=disk&reason=low_space",
                headers={"Authorization": tok},
            )
            assert r.status_code == 200
            for _ in range(100):
                if len((await service.serverless.get_endpoint(ep.endpointId)).workers) == 0:
                    break
                await asyncio.sleep(0.02)

    ep_final = await service.serverless.get_endpoint(ep.endpointId)
    assert ep_final.status == EndpointStatus.UNHEALTHY
    assert ep_final.consecutiveFailures == 3
    assert "disk" in (ep_final.lastError or "")

    # Queued job was failed with reason instead of hanging forever
    j_final = await service.serverless.get_job(ep.endpointId, job.jobId)
    assert j_final.status == JobStatus.FAILED

    # Resetting health via update-endpoint restores ACTIVE status
    reset = await service.serverless.update_endpoint(
        ep.endpointId, UpdateEndpointRequest(resetHealth=True)
    )
    assert reset.status == EndpointStatus.ACTIVE
    assert reset.consecutiveFailures == 0


async def test_deterministic_recycle_on_service_restart(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    db1 = StateDB(tmp_config.db_path)
    svc1 = RigpodService(tmp_config, db1, fake_runtime, fake_gpu, start_callback_server=False)
    await svc1.start()

    ep = await svc1.serverless.create_endpoint(
        CreateEndpointRequest(
            name="restart-ep",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            workerMode=WorkerMode.SDK,
            gpuCount=1,
            minWorkers=0,
            maxWorkers=1,
            maxRetries=0,
        )
    )
    job = await svc1.serverless.run_job(ep.endpointId, RunJobRequest(input={"k": "v"}))
    ep_s = await _wait_worker_count(svc1, ep.endpointId, 1)
    wid = ep_s.workers[0].workerId
    # Claim job so it's IN_PROGRESS when service dies
    svc1.db.claim_next_job_for_worker(endpoint_id=ep.endpointId, worker_id=wid)
    assert (await svc1.get_capacity()).freeGpuCount == 0

    await svc1.stop()
    db1.close()

    # Restart service -> orphaned worker is recycled, GPU freed, interrupted job FAILED
    db2 = StateDB(tmp_config.db_path)
    svc2 = RigpodService(tmp_config, db2, fake_runtime, fake_gpu, start_callback_server=False)
    await svc2.start()
    try:
        assert (await svc2.get_capacity()).freeGpuCount == 1
        assert len((await svc2.serverless.get_endpoint(ep.endpointId)).workers) == 0
        j_after = await svc2.serverless.get_job(ep.endpointId, job.jobId)
        assert j_after.status == JobStatus.FAILED
        assert "restart" in (j_after.error or "").lower()
    finally:
        await svc2.stop()
        db2.close()


async def test_unresponsive_cancelled_worker_recycled_after_grace(
    service: RigpodService, fake_runtime: FakeRuntime
):
    service.config.serverless_cancel_grace_seconds = 1
    ep = await service.serverless.create_endpoint(
        CreateEndpointRequest(
            name="wedged-ep",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            workerMode=WorkerMode.SDK,
            gpuCount=1,
        )
    )
    job = await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"slow": True}))
    ep_s = await _wait_worker_count(service, ep.endpointId, 1)
    wid = ep_s.workers[0].workerId
    service.db.claim_next_job_for_worker(endpoint_id=ep.endpointId, worker_id=wid)

    # Cancel job, simulate sync handler ignoring job-stop past grace deadline
    await service.serverless.cancel_job(ep.endpointId, job.jobId)
    past = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    with service.db.transaction() as cur:
        cur.execute("UPDATE job_attempts SET stop_requested_at = ? WHERE worker_id = ?", (past, wid))

    await service.serverless.autoscale_once()
    assert len((await service.serverless.get_endpoint(ep.endpointId)).workers) == 0
    assert (await service.get_capacity()).freeGpuCount == 1


async def test_orphan_pod_and_worker_containers_swept_by_reconciler(
    service: RigpodService, fake_runtime: FakeRuntime
):
    """Same-instance orphans are swept, while containers from other rigpod instances are untouched."""
    from dataclasses import replace

    from rigpod.runtime.base import ContainerSpec, WorkerContainerSpec
    from tests.fake_runtime import FakeContainer

    # Inject an orphaned pod container belonging to THIS instance
    pod_spec = ContainerSpec(
        pod_id="pod-ghost-1",
        container_name="rigpod-pod-ghost-1",
        image="ubuntu:22.04",
        gpu_uuids=[],
        use_cdi=False,
        workspace_host_path="/tmp/ghost",
        workdir="/workspace",
        shm_size_mb=64,
        memory_limit_mb=None,
        cpu_count=None,
        pids_limit=100,
        log_max_size="10m",
        log_max_file="1",
        no_new_privileges=False,
        command=None,
        keep_alive=True,
        env={},
        ports_spec=[],
        port_bind_address="127.0.0.1",
        instance_id=service.config.instance_id,
    )
    fake_runtime.containers["cid-orphan-pod"] = FakeContainer(
        spec=pod_spec, container_id="cid-orphan-pod", managed=True
    )
    # Inject a pod container belonging to ANOTHER rigpod instance (must NOT be swept!)
    fake_runtime.containers["cid-foreign-pod"] = FakeContainer(
        spec=replace(pod_spec, pod_id="pod-other-1", instance_id="foreign-instance-99"),
        container_id="cid-foreign-pod",
        managed=True,
    )

    # Inject an orphaned worker container belonging to THIS instance
    wrk_spec = WorkerContainerSpec(
        worker_id="wrk-ghost-1",
        endpoint_id="ep-ghost-1",
        container_name="rigpod-wrk-ghost-1",
        image="ubuntu:22.04",
        gpu_uuids=[],
        use_cdi=False,
        network_name="rigpod-serverless",
        shm_size_mb=64,
        memory_limit_mb=None,
        cpu_count=None,
        pids_limit=100,
        log_max_size="10m",
        log_max_file="1",
        instance_id=service.config.instance_id,
    )
    fake_runtime.containers["cid-orphan-wrk"] = FakeContainer(
        spec=wrk_spec, container_id="cid-orphan-wrk", managed=True
    )
    # Inject a worker container belonging to ANOTHER rigpod instance (must NOT be swept!)
    fake_runtime.containers["cid-foreign-wrk"] = FakeContainer(
        spec=replace(wrk_spec, worker_id="wrk-other-1", instance_id="foreign-instance-99"),
        container_id="cid-foreign-wrk",
        managed=True,
    )

    await service.reconcile_once()
    await service.serverless.autoscale_once()

    assert "cid-orphan-pod" not in fake_runtime.containers
    assert "cid-orphan-wrk" not in fake_runtime.containers
    assert "cid-foreign-pod" in fake_runtime.containers
    assert "cid-foreign-wrk" in fake_runtime.containers


async def test_bridge_recreation_rebinds_callback_server_and_reprobes(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    """If `docker network prune` deleted the bridge, recreating it restarts WorkerCallbackServer & re-verifies reachability."""
    tmp_config.serverless_gateway = "127.0.0.1"
    tmp_config.serverless_callback_port = 0  # Ephemeral loopback port for test
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=True)
    await svc.start()
    try:
        # First call binds callback server & probes reachability once
        await svc.serverless.ensure_sdk_callback_ready()
        first_srv = svc.serverless._callback_server
        assert first_srv is not None
        assert fake_runtime.bridge_probe_count == 1

        # Second call without recreation reuses existing server & cached probe
        await svc.serverless.ensure_sdk_callback_ready()
        assert svc.serverless._callback_server is first_srv
        assert fake_runtime.bridge_probe_count == 1

        # Simulate `docker network prune` -> next ensure_serverless_network returns recreated=True!
        fake_runtime.next_network_recreated = True
        await svc.serverless.ensure_sdk_callback_ready()
        assert svc.serverless._callback_server is not None
        assert svc.serverless._callback_server is not first_srv
        assert fake_runtime.bridge_probe_count == 2
    finally:
        await svc.stop()
        db.close()

