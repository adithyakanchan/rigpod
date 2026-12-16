"""MCP stdio server exposing rigpod's 13 Step-1 tools over the local Unix socket."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from rigpod import __version__
from rigpod.client import RigpodClient
from rigpod.config import RigpodConfig
from rigpod.errors import RigpodError

MCP_INSTRUCTIONS = """\
rigpod manages GPU and CPU pods on a local Linux host via Docker.

Recommended workflow:
1. Call `get-capacity` first to check free GPUs, VRAM, external GPU processes, and free disk space.
2. Call `create-pod` to start a pod (returns immediately in PROVISIONING state). Pass `keepAlive: true` for base images like `nvidia/cuda:*` or `pytorch/pytorch:*` whose default command exits immediately. Poll `get-pod` until `status` is `RUNNING` and `gpuHealthy` is `true`.
3. Use `exec-pod` for short setup/inspection commands (argv array, no shell, max 25s).
4. Use `start-process`, `get-process`, `list-processes`, and `stop-process` for long-running GPU training/inference jobs (they survive service restarts and can be stopped cleanly by process group).
5. Save outputs in `/workspace`. Before calling `delete-pod` (which permanently deletes the container and `/workspace`), fetch any files you need. Use `stop-pod` to release the GPU while keeping the container disk and `/workspace`.
"""


def _format_result(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=False)


def build_mcp_server(
    client: RigpodClient | None = None,
    *,
    config: RigpodConfig | None = None,
) -> MCPServer:
    cfg = config or RigpodConfig.load()
    api = client or RigpodClient(cfg.socket_path)

    server = MCPServer(
        name="rigpod",
        version=__version__,
        instructions=MCP_INSTRUCTIONS,
        log_level="WARNING",
    )

    async def _call(
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> str:
        try:
            data = await api.request_async(
                method, path, json_body=json_body, params=params
            )
            return _format_result(data)
        except RigpodError as exc:
            raise ValueError(f"[{exc.code}] {exc.message}") from exc

    @server.tool(
        name="get-capacity",
        description="Inspect host CPU, RAM, disk space, NVIDIA GPUs (with VRAM usage, external processes, CDI support, and current pod allocations), and Docker status.",
        annotations=ToolAnnotations(
            title="Get Host Capacity",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_capacity() -> str:
        return await _call("GET", "/v1/capacity")

    @server.tool(
        name="create-pod",
        description=(
            "Create and provision a new pod. Returns immediately in PROVISIONING state; "
            "poll `get-pod` for image pull progress and RUNNING status. Pass `keepAlive: true` "
            "for interactive/training pods whose image would otherwise exit immediately. "
            "Pass `gpuCount: 0` for a CPU-only pod. Environment values are redacted in responses."
        ),
        annotations=ToolAnnotations(
            title="Create Pod",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def create_pod(
        name: str,
        image: str,
        gpuCount: int = 1,
        gpuIds: list[str] | None = None,
        command: list[str] | None = None,
        keepAlive: bool = False,
        env: dict[str, str] | None = None,
        ports: list[str] | None = None,
        shmSizeMb: int | None = None,
        memoryLimitMb: int | None = None,
        cpuCount: float | None = None,
        workdir: str = "/workspace",
        requestKey: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "name": name,
            "image": image,
            "gpuCount": gpuCount,
            "keepAlive": keepAlive,
            "workdir": workdir,
        }
        if gpuIds is not None:
            payload["gpuIds"] = gpuIds
        if command is not None:
            payload["command"] = command
        if env is not None:
            payload["env"] = env
        if ports is not None:
            payload["ports"] = ports
        if shmSizeMb is not None:
            payload["shmSizeMb"] = shmSizeMb
        if memoryLimitMb is not None:
            payload["memoryLimitMb"] = memoryLimitMb
        if cpuCount is not None:
            payload["cpuCount"] = cpuCount
        if requestKey is not None:
            payload["requestKey"] = requestKey
        return await _call("POST", "/v1/pods", json_body=payload)

    @server.tool(
        name="list-pods",
        description="List all rigpod pods, optionally filtered by status (PROVISIONING, STARTING, RUNNING, EXITED, ERROR). Environment values are redacted.",
        annotations=ToolAnnotations(
            title="List Pods",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_pods(status: str | None = None) -> str:
        params = {"status": status} if status else None
        return await _call("GET", "/v1/pods", params=params)

    @server.tool(
        name="get-pod",
        description="Get full status, image pull progress, GPU health, port mappings (with SSH tunnel hints), and workspace details for a pod.",
        annotations=ToolAnnotations(
            title="Get Pod",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_pod(podId: str, includeWorkspaceSize: bool = False) -> str:
        params = {"includeWorkspaceSize": "true"} if includeWorkspaceSize else None
        return await _call("GET", f"/v1/pods/{podId}", params=params)

    @server.tool(
        name="start-pod",
        description=(
            "Start a stopped pod, reacquiring its GPU(s). Refuses if container recreation is "
            "needed (which loses container-disk changes while preserving /workspace) unless "
            "`recreateIfMissing: true` is passed."
        ),
        annotations=ToolAnnotations(
            title="Start Pod",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def start_pod(
        podId: str,
        gpuIds: list[str] | None = None,
        recreateIfMissing: bool = False,
    ) -> str:
        payload: dict[str, Any] = {"recreateIfMissing": recreateIfMissing}
        if gpuIds is not None:
            payload["gpuIds"] = gpuIds
        return await _call("POST", f"/v1/pods/{podId}/start", json_body=payload)

    @server.tool(
        name="stop-pod",
        description="Stop a running pod, interrupting its running processes and releasing its GPU(s). Keeps the container disk and /workspace intact.",
        annotations=ToolAnnotations(
            title="Stop Pod",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def stop_pod(podId: str, timeoutSeconds: int = 10) -> str:
        return await _call(
            "POST",
            f"/v1/pods/{podId}/stop",
            json_body={"timeoutSeconds": timeoutSeconds},
        )

    @server.tool(
        name="delete-pod",
        description="Permanently delete a pod, its Docker container, and its /workspace directory, releasing any reserved GPUs. Fetch needed results first.",
        annotations=ToolAnnotations(
            title="Delete Pod",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_pod(podId: str) -> str:
        return await _call("DELETE", f"/v1/pods/{podId}")

    @server.tool(
        name="exec-pod",
        description=(
            "Run a short command inside a running pod as an argv array (no shell interpolation). "
            "Strictly capped at 25 seconds; timed-out commands have their whole process group killed. "
            "Use `start-process` for longer GPU jobs."
        ),
        annotations=ToolAnnotations(
            title="Exec Command in Pod",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def exec_pod(
        podId: str,
        command: list[str],
        timeoutSeconds: int = 25,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "command": command,
            "timeoutSeconds": timeoutSeconds,
        }
        if workdir is not None:
            payload["workdir"] = workdir
        if env is not None:
            payload["env"] = env
        return await _call("POST", f"/v1/pods/{podId}/exec", json_body=payload)

    @server.tool(
        name="stream-pod-logs",
        description="Read a bounded snapshot of container stdout/stderr logs with a `since` cursor for incremental polling.",
        annotations=ToolAnnotations(
            title="Stream Pod Logs",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def stream_pod_logs(
        podId: str,
        tail: int = 200,
        since: str | None = None,
        maxBytes: int = 65536,
    ) -> str:
        params: dict[str, Any] = {"tail": tail, "maxBytes": maxBytes}
        if since:
            params["since"] = since
        return await _call("GET", f"/v1/pods/{podId}/logs", params=params)

    @server.tool(
        name="start-process",
        description=(
            "Launch a long-running detached job inside a running pod (argv array, own process group). "
            "Survives rigpod service restarts. Poll progress with `get-process` and stop with `stop-process`."
        ),
        annotations=ToolAnnotations(
            title="Start Long Process",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def start_process(
        podId: str,
        command: list[str],
        name: str | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {"command": command}
        if name is not None:
            payload["name"] = name
        if workdir is not None:
            payload["workdir"] = workdir
        if env is not None:
            payload["env"] = env
        return await _call("POST", f"/v1/pods/{podId}/processes", json_body=payload)

    @server.tool(
        name="list-processes",
        description="List all managed processes started in a pod with live refreshed status.",
        annotations=ToolAnnotations(
            title="List Pod Processes",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_processes(podId: str) -> str:
        return await _call("GET", f"/v1/pods/{podId}/processes")

    @server.tool(
        name="get-process",
        description="Inspect a managed process in a pod: live status (RUNNING, COMPLETED, FAILED, STOPPED, INTERRUPTED), exit code, and bounded log tail.",
        annotations=ToolAnnotations(
            title="Get Pod Process",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_process(
        podId: str,
        processId: str,
        tailLines: int = 100,
        maxBytes: int = 32768,
    ) -> str:
        return await _call(
            "GET",
            f"/v1/pods/{podId}/processes/{processId}",
            params={"tailLines": tailLines, "maxBytes": maxBytes},
        )

    @server.tool(
        name="stop-process",
        description="Stop a running process inside a pod by sending TERM to its process group, waiting `graceSeconds`, and sending KILL if still alive.",
        annotations=ToolAnnotations(
            title="Stop Pod Process",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def stop_process(
        podId: str,
        processId: str,
        graceSeconds: int = 5,
    ) -> str:
        return await _call(
            "POST",
            f"/v1/pods/{podId}/processes/{processId}/stop",
            json_body={"graceSeconds": graceSeconds},
        )

    return server


def run_mcp_stdio(socket_path: Path | None = None) -> None:
    cfg = RigpodConfig.load()
    if socket_path is not None:
        cfg.socket_path = socket_path
    server = build_mcp_server(config=cfg)
    server.run(transport="stdio")
