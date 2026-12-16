"""Real `runpod` Python SDK subprocess contract tests against rigpod's WorkerCallbackServer.

Runs actual `runpod.serverless.start(...)` worker processes against our real uvicorn
WorkerCallbackServer on loopback (no Docker needed) to verify end-to-end wire compatibility:
- Sync handler + `progress_update` + JSON output
- Generator streaming (`job-stream` + `job-done?isStream=true`)
- `refresh_worker=True` (`stopPod: true`)
- Async handler cancellation via `job-stop` + STOPPING lease clearing
- Startup fitness check failure (`ping?status=unhealthy`)
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import sys
from pathlib import Path

import pytest

from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.models import (
    CreateEndpointRequest,
    JobStatus,
    RunJobRequest,
    WorkerMode,
    WorkerStatus,
)
from rigpod.service import RigpodService
from rigpod.worker_callback import WorkerCallbackServer
from tests.fake_runtime import FakeGpuProvider, FakeRuntime

runpod = pytest.importorskip("runpod")


def _register_sdk_worker(
    service: RigpodService, endpoint_id: str, config_version: int, port: int
) -> tuple[str, dict[str, str]]:
    """Insert a worker row and return (worker_id, env_dict) for spawning a real SDK subprocess."""
    worker_id = f"wrk-sdk-{secrets.token_hex(4)}"
    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    wrow = service.db.create_worker_with_reservation(
        worker_id=worker_id,
        endpoint_id=endpoint_id,
        config_version=config_version,
        gpu_count=0,
        gpu_shared=False,
        available_gpu_uuids=[],
        token_hash=token_hash,
    )
    assert wrow is not None
    service.db.update_worker(
        worker_id,
        status=WorkerStatus.INITIALIZING.value,
        container_ip="127.0.0.1",
    )
    base = f"http://127.0.0.1:{port}/worker/v2/{endpoint_id}"
    env = {
        **os.environ,
        "HOME": "/tmp",  # Avoid reading any user ~/.runpod/config.toml!
        "RUNPOD_POD_ID": worker_id,
        "RUNPOD_ENDPOINT_ID": endpoint_id,
        "RUNPOD_AI_API_KEY": raw_token,
        "RUNPOD_WEBHOOK_GET_JOB": f"{base}/job-take/$ID?v=1",
        "RUNPOD_WEBHOOK_POST_OUTPUT": f"{base}/job-done/$RUNPOD_POD_ID/$ID?v=1",
        "RUNPOD_WEBHOOK_POST_STREAM": f"{base}/job-stream/$RUNPOD_POD_ID/$ID?v=1",
        "RUNPOD_WEBHOOK_PING": f"{base}/ping/$RUNPOD_POD_ID?v=1",
        "RUNPOD_PING_INTERVAL": "1000",
        "RUNPOD_MIN_DISK_PERCENT": "0",
        "RUNPOD_MIN_MEMORY_GB": "0",
        "RUNPOD_SKIP_FITNESS_CHECKS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "RUNPOD_LOG_LEVEL": "ERROR",
    }
    return worker_id, env


async def _spawn_worker_proc(script: str, env: dict[str, str]) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def _kill_proc(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()


async def test_real_runpod_sdk_sync_streaming_refresh_and_cancel(tmp_path: Path):
    cfg = RigpodConfig(
        data_root=tmp_path / "data",
        socket_path=tmp_path / "run" / "rigpod.sock",
        reconcile_interval_seconds=60.0,
        serverless_autoscale_interval_seconds=60.0,
    )
    cfg.ensure_dirs()
    db = StateDB(cfg.db_path)
    rt = FakeRuntime()
    gpu = FakeGpuProvider(gpus=[])
    svc = RigpodService(cfg, db, rt, gpu, start_callback_server=False)
    await svc.start()

    cb_server = WorkerCallbackServer(
        serverless=svc.serverless,
        host="127.0.0.1",
        port=0,
        max_payload_bytes=cfg.serverless_max_payload_bytes,
        enforce_peer_ip=False,
    )
    await cb_server.start()
    procs: list[asyncio.subprocess.Process] = []

    try:
        # 1. Sync handler + progress_update + JSON result
        ep1 = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="sdk-real-sync",
                image="ubuntu:22.04",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                minWorkers=0,
                maxWorkers=1,
            )
        )
        _w1, env1 = _register_sdk_worker(svc, ep1.endpointId, ep1.configVersion, cb_server.port)
        sync_script = """
import time, runpod
def handler(job):
    runpod.serverless.progress_update(job, {"stage": "working"})
    time.sleep(0.2)
    return {"doubled": job["input"]["val"] * 2}
runpod.serverless.start({"handler": handler})
"""
        p1 = await _spawn_worker_proc(sync_script, env1)
        procs.append(p1)

        j1 = await svc.serverless.run_job(
            ep1.endpointId, RunJobRequest(input={"val": 21}, waitSeconds=15)
        )
        assert j1.status == JobStatus.COMPLETED
        assert j1.output == {"doubled": 42}
        await _kill_proc(p1)

        # 2. Async generator streaming handler
        ep2 = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="sdk-real-stream",
                image="ubuntu:22.04",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                minWorkers=0,
                maxWorkers=1,
            )
        )
        _w2, env2 = _register_sdk_worker(svc, ep2.endpointId, ep2.configVersion, cb_server.port)
        stream_script = """
import asyncio, runpod
async def handler(job):
    for tok in job["input"]["tokens"]:
        await asyncio.sleep(0.05)
        yield {"token": tok}
runpod.serverless.start({"handler": handler, "return_aggregate_stream": False})
"""
        p2 = await _spawn_worker_proc(stream_script, env2)
        procs.append(p2)

        j2 = await svc.serverless.run_job(
            ep2.endpointId, RunJobRequest(input={"tokens": ["a", "b", "c"]}, waitSeconds=15)
        )
        assert j2.status == JobStatus.COMPLETED
        assert j2.output == [{"token": "a"}, {"token": "b"}, {"token": "c"}]
        j2_chunks = await svc.serverless.get_job(ep2.endpointId, j2.jobId, since_seq=0)
        assert j2_chunks.streamChunks and len(j2_chunks.streamChunks) == 3
        await _kill_proc(p2)

        # 3. refresh_worker=True -> sends stopPod: true -> worker transitions to DRAINING/STOPPED
        ep3 = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="sdk-real-refresh",
                image="ubuntu:22.04",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                minWorkers=0,
                maxWorkers=1,
            )
        )
        w3, env3 = _register_sdk_worker(svc, ep3.endpointId, ep3.configVersion, cb_server.port)
        refresh_script = """
import runpod
def handler(job):
    return {"refreshed": True, "refresh_worker": True}
runpod.serverless.start({"handler": handler})
"""
        p3 = await _spawn_worker_proc(refresh_script, env3)
        procs.append(p3)

        j3 = await svc.serverless.run_job(
            ep3.endpointId, RunJobRequest(input={}, waitSeconds=15)
        )
        assert j3.status == JobStatus.COMPLETED
        assert j3.output["refreshed"] is True
        # Give recycle task a moment to transition worker out of IDLE
        for _ in range(40):
            w3_row = svc.db.get_worker(w3)
            if w3_row and w3_row["status"] in (WorkerStatus.DRAINING.value, WorkerStatus.STOPPED.value):
                break
            await asyncio.sleep(0.05)
        w3_row = svc.db.get_worker(w3)
        assert w3_row and w3_row["status"] in (WorkerStatus.DRAINING.value, WorkerStatus.STOPPED.value)
        await _kill_proc(p3)

        # 4. Async handler cancellation via job-stop -> STOPPING lease clears via ping!
        ep4 = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="sdk-real-cancel",
                image="ubuntu:22.04",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                minWorkers=0,
                maxWorkers=1,
            )
        )
        w4, env4 = _register_sdk_worker(svc, ep4.endpointId, ep4.configVersion, cb_server.port)
        cancel_script = """
import asyncio, runpod
async def handler(job):
    await asyncio.sleep(60)
    return {"done": True}
runpod.serverless.start({"handler": handler})
"""
        p4 = await _spawn_worker_proc(cancel_script, env4)
        procs.append(p4)

        j4 = await svc.serverless.run_job(ep4.endpointId, RunJobRequest(input={}))
        # Wait until real SDK claims job4 (IN_PROGRESS)
        for _ in range(100):
            cur = await svc.serverless.get_job(ep4.endpointId, j4.jobId)
            if cur.status == JobStatus.IN_PROGRESS:
                break
            await asyncio.sleep(0.1)
        assert (await svc.serverless.get_job(ep4.endpointId, j4.jobId)).status == JobStatus.IN_PROGRESS

        c4 = await svc.serverless.cancel_job(ep4.endpointId, j4.jobId)
        assert c4.status == JobStatus.CANCELLED

        # Wait for SDK to receive job-stop, cancel async task, and report empty job_id on next ping!
        for _ in range(100):
            if svc.db.count_active_leases_for_worker(w4) == 0:
                break
            await asyncio.sleep(0.1)
        assert svc.db.count_active_leases_for_worker(w4) == 0
        await _kill_proc(p4)

        # 5. Real SDK startup fitness check failure -> ping?status=unhealthy marks worker ERROR
        ep5 = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="sdk-real-unhealthy",
                image="ubuntu:22.04",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                minWorkers=0,
                maxWorkers=1,
            )
        )
        w5, env5 = _register_sdk_worker(svc, ep5.endpointId, ep5.configVersion, cb_server.port)
        env5["RUNPOD_SKIP_FITNESS_CHECKS"] = "0"
        env5["RUNPOD_SKIP_GPU_CHECK"] = "1"
        env5["RUNPOD_MIN_DISK_PERCENT"] = "99.99"
        p5 = await _spawn_worker_proc(sync_script, env5)
        procs.append(p5)
        await asyncio.wait_for(p5.wait(), timeout=15.0)
        assert p5.returncode != 0
        w5_row = svc.db.get_worker(w5)
        assert w5_row is not None
        assert w5_row["status"] in (WorkerStatus.ERROR.value, WorkerStatus.STOPPED.value)
        ep5_after = await svc.serverless.get_endpoint(ep5.endpointId)
        assert ep5_after.consecutiveFailures == 1
        assert ep5_after.lastError is not None
        assert "disk" in ep5_after.lastError.lower() or "unhealthy" in ep5_after.lastError.lower()
    finally:
        for p in procs:
            await _kill_proc(p)
        await cb_server.stop()
        await svc.stop()
        db.close()
