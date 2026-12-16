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
    CreateEndpointRequest,
    CreatePodRequest,
    CreateSecretRequest,
    CreateVolumeRequest,
    ExecPodRequest,
    JobStatus,
    PodStatus,
    ProcessStatus,
    RunJobRequest,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
    VolumeMountSpec,
    WorkerMode,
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


def test_real_docker_existing_network_without_isolation_is_rejected():
    import docker

    name = "rigpod-it-foreign"
    client = docker.from_env()
    network = client.networks.create(name, driver="bridge")
    try:
        with pytest.raises(ConflictError):
            DockerRuntime().ensure_serverless_network(
                network_name=name,
                bridge_name="rigpodit1",
                subnet="172.30.242.0/24",
                gateway="172.30.242.1",
            )
        network.reload()  # still there
    finally:
        network.remove()
        client.close()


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
    rt = DockerRuntime()  # the default helper image, pulled by digest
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

        # 5. The Jupyter token reaches the server through a private file, not its arguments
        fake_jupyter = (
            'if [ "$2" = --version ]; then exit 0; fi\n'
            'cfg="${JUPYTER_CONFIG_PATH%%:*}/jupyter_server_config.json"\n'
            '{ echo "args: $*"; stat -c "mode: %a" "$cfg"; cat "$cfg"; } > /root/out.tmp\n'
            "mv /root/out.tmp /root/jupyter.txt\n"
        )
        install = "printf '#!/bin/sh\\n%s' \"$1\" > /usr/bin/jupyter && chmod 755 /usr/bin/jupyter"
        await svc.exec_pod(
            pod_id, ExecPodRequest(command=["sh", "-c", install, "install", fake_jupyter])
        )
        assert restarted.containerId
        assert rt.start_jupyter_server(restarted.containerId, token="tok-123")[0] is True
        wait = "for i in 1 2 3 4 5 6 7 8 9 10; do cat /root/jupyter.txt && exit; sleep 1; done"
        seen = await svc.exec_pod(pod_id, ExecPodRequest(command=["sh", "-c", wait]))
        args, mode, config = seen.output.strip().splitlines()[-3:]
        assert args.startswith("args: lab --ip=0.0.0.0") and "tok-123" not in args
        assert mode == "mode: 600"
        assert '"IdentityProvider":{"token":"tok-123"}' in config

        # 6. Delete cleans root-owned /workspace via helper container without touching host_secret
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


async def test_real_docker_serverless_http_and_sdk_workers_over_bridge(docker_env):
    """Real Docker Engine test: both `http` mode and `sdk` mode CPU workers on `rigpod-serverless` bridge."""
    cfg, _root = docker_env
    cfg.serverless_network_name = "rigpod-serverless-it"
    cfg.serverless_bridge_name = "rigpodit0"
    cfg.serverless_subnet = "172.30.241.0/24"
    cfg.serverless_gateway = "172.30.241.1"
    cfg.serverless_callback_port = 18788
    cfg.serverless_autoscale_interval_seconds = 0.5

    rt = DockerRuntime(helper_image="python:3.12-alpine")
    db = StateDB(cfg.db_path)
    svc = RigpodService(cfg, db, rt, NvmlGpuProvider(), start_callback_server=True)
    await svc.start()

    ep_http_id = None
    ep_sdk_id = None
    try:
        # 1. HTTP-mode worker container (pure stdlib Python HTTP server listening on 0.0.0.0:8000)
        http_worker_code = (
            "import json; from http.server import HTTPServer, BaseHTTPRequestHandler\n"
            "class H(BaseHTTPRequestHandler):\n"
            "  def log_message(self, *a): pass\n"
            "  def do_GET(self):\n"
            "    self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            "  def do_POST(self):\n"
            "    d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
            "    out = json.dumps({'sum': d['a'] + d['b'], 'mode': 'http'}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(out)\n"
            "HTTPServer(('0.0.0.0', 8000), H).serve_forever()\n"
        )
        ep_http = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="it-http-ep",
                image="python:3.12-alpine",
                workerMode=WorkerMode.HTTP,
                gpuCount=0,
                command=["python3", "-c", http_worker_code],
                httpPort=8000,
                httpHealthPath="/health",
                httpInvokePath="/invoke",
                minWorkers=0,
                maxWorkers=1,
                idleTimeoutSeconds=2,
            )
        )
        ep_http_id = ep_http.endpointId
        j_http = await svc.serverless.run_job(
            ep_http_id, RunJobRequest(input={"a": 17, "b": 25}, waitSeconds=30)
        )
        assert j_http.status == JobStatus.COMPLETED
        assert j_http.output == {"sum": 42, "mode": "http"}

        # Wait for idle scale-to-zero
        for _ in range(30):
            await svc.serverless.autoscale_once()
            if len((await svc.serverless.get_endpoint(ep_http_id)).workers) == 0:
                break
            await asyncio.sleep(0.25)
        assert len((await svc.serverless.get_endpoint(ep_http_id)).workers) == 0

        # 2. SDK-mode worker container over the real Docker bridge callback server!
        sdk_worker_code = (
            "import json, os, time, urllib.request\n"
            "wid = os.environ['RUNPOD_POD_ID']\n"
            "key = os.environ['RUNPOD_AI_API_KEY']\n"
            "get_url = os.environ['RUNPOD_WEBHOOK_GET_JOB'].replace('$ID', wid)\n"
            "done_tpl = os.environ['RUNPOD_WEBHOOK_POST_OUTPUT'].replace('$RUNPOD_POD_ID', wid)\n"
            "stream_tpl = os.environ['RUNPOD_WEBHOOK_POST_STREAM'].replace('$RUNPOD_POD_ID', wid)\n"
            "ping_url = os.environ['RUNPOD_WEBHOOK_PING'].replace('$RUNPOD_POD_ID', wid)\n"
            "urllib.request.urlopen(urllib.request.Request(ping_url, headers={'Authorization': key})).read()\n"
            "while True:\n"
            "  req = urllib.request.Request(get_url + '&job_in_progress=0', headers={'Authorization': key})\n"
            "  try:\n"
            "    with urllib.request.urlopen(req, timeout=10) as r:\n"
            "      if r.status == 204:\n"
            "        continue\n"
            "      job = json.loads(r.read().decode())\n"
            "  except Exception:\n"
            "    time.sleep(0.5); continue\n"
            "  jid = job['id']; inp = job['input']\n"
            "  for ch in ['chunk-1', 'chunk-2']:\n"
            "    sreq = urllib.request.Request(stream_tpl.replace('$ID', jid) + '&isStream=false', data=json.dumps({'output': ch}).encode(), headers={'Authorization': key, 'Content-Type': 'application/x-www-form-urlencoded'})\n"
            "    urllib.request.urlopen(sreq).read()\n"
            "  dreq = urllib.request.Request(done_tpl.replace('$ID', jid) + '&isStream=true', data=json.dumps({'output': []}).encode(), headers={'Authorization': key, 'Content-Type': 'application/x-www-form-urlencoded'})\n"
            "  urllib.request.urlopen(dreq).read()\n"
        )
        ep_sdk = await svc.serverless.create_endpoint(
            CreateEndpointRequest(
                name="it-sdk-ep",
                image="python:3.12-alpine",
                workerMode=WorkerMode.SDK,
                gpuCount=0,
                command=["python3", "-c", sdk_worker_code],
                minWorkers=0,
                maxWorkers=1,
                idleTimeoutSeconds=2,
            )
        )
        ep_sdk_id = ep_sdk.endpointId
        j_sdk = await svc.serverless.run_job(
            ep_sdk_id, RunJobRequest(input={"hello": "bridge"}, waitSeconds=30)
        )
        assert j_sdk.status == JobStatus.COMPLETED
        assert j_sdk.output == ["chunk-1", "chunk-2"]
        j_stream = await svc.serverless.get_job(ep_sdk_id, j_sdk.jobId, since_seq=0)
        assert j_stream.streamChunks and len(j_stream.streamChunks) == 2
    finally:
        if ep_http_id:
            try:
                await svc.serverless.delete_endpoint(ep_http_id)
            except Exception:
                pass
        if ep_sdk_id:
            try:
                await svc.serverless.delete_endpoint(ep_sdk_id)
            except Exception:
                pass
        await svc.stop()
        db.close()
        try:
            rt._get_client().networks.get("rigpod-serverless-it").remove()
        except Exception:
            pass

