"""Security hardening, Unix socket permissions, API, and 13-tool MCP tests."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

import httpx
import pydantic
import pytest

from rigpod.api import bind_private_unix_socket, create_app
from rigpod.client import RigpodClient
from rigpod.config import RigpodConfig
from rigpod.mcp_server import MCP_INSTRUCTIONS, build_mcp_server
from rigpod.models import CreatePodRequest, ExecPodRequest, PodStatus, StartProcessRequest
from rigpod.service import RigpodService
from tests.fake_runtime import FakeRuntime

EXPECTED_TOOLS = {
    "get-capacity",
    "create-pod",
    "list-pods",
    "get-pod",
    "update-pod",
    "start-pod",
    "stop-pod",
    "delete-pod",
    "exec-pod",
    "stream-pod-logs",
    "start-process",
    "list-processes",
    "get-process",
    "stop-process",
    "create-template",
    "list-templates",
    "get-template",
    "delete-template",
    "create-volume",
    "list-volumes",
    "get-volume",
    "delete-volume",
    "create-secret",
    "list-secrets",
    "delete-secret",
    "create-registry",
    "list-registries",
    "delete-registry",
    "create-endpoint",
    "list-endpoints",
    "get-endpoint",
    "update-endpoint",
    "delete-endpoint",
    "run-job",
    "get-job",
    "list-jobs",
    "cancel-job",
    "purge-endpoint-queue",
}


def test_nvidia_visible_devices_rejected_everywhere():
    with pytest.raises(pydantic.ValidationError):
        CreatePodRequest(
            name="bad-env",
            image="ubuntu:22.04",
            gpuCount=0,
            env={"NVIDIA_VISIBLE_DEVICES": "all"},
        )
    with pytest.raises(pydantic.ValidationError):
        CreatePodRequest(
            name="bad-env-lower",
            image="ubuntu:22.04",
            gpuCount=0,
            env={"nvidia_visible_devices": "0"},
        )
    with pytest.raises(pydantic.ValidationError):
        ExecPodRequest(command=["env"], env={"NVIDIA_VISIBLE_DEVICES": "all"})
    with pytest.raises(pydantic.ValidationError):
        StartProcessRequest(command=["env"], env={"NVIDIA_VISIBLE_DEVICES": "all"})


def test_forbidden_docker_options_rejected():
    for bad_field in (
        {"privileged": True},
        {"devices": ["/dev/sda"]},
        {"capabilities": ["SYS_ADMIN"]},
        {"securityOpt": ["apparmor=unconfined"]},
        {"sysctls": {"net.ipv4.ip_forward": "1"}},
        {"volumes": ["/etc:/host-etc"]},
    ):
        with pytest.raises(pydantic.ValidationError):
            CreatePodRequest(name="bad", image="ubuntu:22.04", gpuCount=0, **bad_field)


async def test_cpu_pod_sets_nvidia_visible_devices_void(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod = await service.create_pod(
        CreatePodRequest(
            name="cpu-only",
            image="nvidia/cuda:12.4.1-base-ubuntu22.04",
            gpuCount=0,
            keepAlive=True,
        )
    )
    for _ in range(100):
        cur = await service.get_pod(pod.podId)
        if cur.status == PodStatus.RUNNING:
            break
        await asyncio.sleep(0.02)

    assert len(fake_runtime.created_specs) == 1
    spec = fake_runtime.created_specs[0]
    assert spec.gpu_uuids == []
    assert spec.env.get("NVIDIA_VISIBLE_DEVICES") == "void"


def test_private_unix_socket_permissions():
    short_dir = Path(tempfile.mkdtemp(prefix="rp-", dir="/tmp"))
    sock_path = short_dir / "priv" / "rigpod.sock"
    sock = bind_private_unix_socket(sock_path)
    try:
        dir_mode = stat.S_IMODE(os.stat(sock_path.parent).st_mode)
        sock_mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert dir_mode == 0o700
        assert sock_mode == 0o600
    finally:
        sock.close()
        shutil.rmtree(short_dir, ignore_errors=True)


async def test_mcp_server_registers_all_13_tools_and_executes_end_to_end(
    service: RigpodService, tmp_config: RigpodConfig
):
    app = create_app(service)

    class _InProcessClient(RigpodClient):
        def _make_async_client(self) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://rigpod.local",
            )

        async def request_async(self, method, path, *, json_body=None, params=None):
            async with self._make_async_client() as client:
                resp = await client.request(method, path, json=json_body, params=params)
                return self._handle_response(resp)

    mcp = build_mcp_server(client=_InProcessClient(tmp_config.socket_path))
    assert mcp.instructions == MCP_INSTRUCTIONS

    tools = await mcp.list_tools()
    tool_by_name = {t.name: t for t in tools}
    assert set(tool_by_name.keys()) == EXPECTED_TOOLS
    assert len(tool_by_name) == 38

    # Verify read-only vs destructive annotations
    assert tool_by_name["get-capacity"].annotations.read_only_hint is True
    assert tool_by_name["list-pods"].annotations.read_only_hint is True
    assert tool_by_name["delete-pod"].annotations.destructive_hint is True
    assert tool_by_name["stop-process"].annotations.destructive_hint is True
    # Anything that runs caller-chosen code or discards state must be marked destructive
    for name in (
        "create-pod",
        "update-pod",
        "start-pod",
        "stop-pod",
        "exec-pod",
        "start-process",
        "create-secret",
        "create-endpoint",
        "update-endpoint",
    ):
        assert tool_by_name[name].annotations.destructive_hint is True, name
    for name in ("exec-pod", "start-process", "run-job"):
        assert tool_by_name[name].annotations.open_world_hint is True, name

    # Call tools end-to-end through MCPServer -> RigpodClient -> FastAPI -> RigpodService
    def _parse_mcp_result(res):
        assert not getattr(res, "is_error", False), f"MCP error: {res}"
        blocks = res.content if hasattr(res, "content") else (res[0] if isinstance(res, tuple) else res)
        return json.loads(blocks[0].text)

    cap = _parse_mcp_result(await mcp.call_tool("get-capacity", {}))
    assert cap["totalGpuCount"] == 1
    assert cap["freeGpuCount"] == 1

    created = _parse_mcp_result(
        await mcp.call_tool(
            "create-pod",
            {
                "name": "mcp-pod",
                "image": "nvidia/cuda:12.4.1-base-ubuntu22.04",
                "gpuCount": 1,
                "keepAlive": True,
                "env": {"HF_TOKEN": "hf_super_secret"},
            },
        )
    )
    pod_id = created["podId"]
    assert created["env"]["HF_TOKEN"] == "***REDACTED***"

    # Poll get-pod until RUNNING
    for _ in range(100):
        pod_data = _parse_mcp_result(await mcp.call_tool("get-pod", {"podId": pod_id}))
        if pod_data["status"] == "RUNNING":
            break
        await asyncio.sleep(0.02)
    assert pod_data["status"] == "RUNNING"
    assert pod_data["gpuHealthy"] is True

    exec_out = _parse_mcp_result(
        await mcp.call_tool(
            "exec-pod", {"podId": pod_id, "command": ["echo", "hello"]}
        )
    )
    assert exec_out["exitCode"] == 0

    proc = _parse_mcp_result(
        await mcp.call_tool(
            "start-process",
            {"podId": pod_id, "name": "job1", "command": ["python3", "train.py"]},
        )
    )
    proc_id = proc["processId"]

    procs = _parse_mcp_result(await mcp.call_tool("list-processes", {"podId": pod_id}))
    assert len(procs) == 1

    proc_get = _parse_mcp_result(
        await mcp.call_tool("get-process", {"podId": pod_id, "processId": proc_id})
    )
    assert proc_get["status"] == "RUNNING"

    proc_stop = _parse_mcp_result(
        await mcp.call_tool(
            "stop-process", {"podId": pod_id, "processId": proc_id, "graceSeconds": 1}
        )
    )
    assert proc_stop["status"] == "STOPPED"

    logs = _parse_mcp_result(await mcp.call_tool("stream-pod-logs", {"podId": pod_id}))
    assert "container started" in logs["logs"]

    stopped = _parse_mcp_result(await mcp.call_tool("stop-pod", {"podId": pod_id}))
    assert stopped["status"] == "EXITED"

    started = _parse_mcp_result(await mcp.call_tool("start-pod", {"podId": pod_id}))
    assert started["status"] == "RUNNING"

    deleted = _parse_mcp_result(await mcp.call_tool("delete-pod", {"podId": pod_id}))
    assert deleted["deletedContainer"] is True
    assert deleted["deletedWorkspace"] is True
