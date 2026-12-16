"""MCP stdio server exposing rigpod's 38 tools (pods, processes, templates, volumes, secrets, registries, and local serverless endpoints/jobs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from rigpod import __version__
from rigpod.client import RigpodClient
from rigpod.config import RigpodConfig
from rigpod.errors import RigpodError
from rigpod.validation import describe_validation_errors, summarize

MCP_INSTRUCTIONS = """\
rigpod manages GPU and CPU pods on a local Linux host via Docker.

Recommended workflow:
1. Call `get-capacity` first to check free/shared GPUs, VRAM, external GPU processes, queued pods, and free disk space.
2. Call `create-pod` (optionally referencing a saved `templateId`, shared `volumes`, `secretNames`, and `registryId`).
   - Pass `keepAlive: true` for base images like `nvidia/cuda:*` or `pytorch/pytorch:*` whose default command exits immediately.
   - Pass `gpuShared: true` only when intentionally sharing a GPU across multiple pods (VRAM is not hard-capped per pod).
   - Pass `queueIfBusy: true` to enqueue the pod in FIFO order when the GPU is busy.
   - Pass `autoStopAfterMinutes` to automatically stop idle/forgotten pods and release the GPU.
   - Pass `enableSsh: true` / `enableJupyter: true` to expose SSH (port 22) or Jupyter (port 8888) on loopback with tunnel hints. For the Jupyter sign-in link, ask the user to run `rigpod jupyter <pod>` on the GPU host.
   - Poll `get-pod` until `status` is `RUNNING` and `gpuHealthy` is `true`.
3. Use `exec-pod` for short setup/inspection commands (argv array, no shell, max 25s).
4. Use `start-process`, `get-process`, `list-processes`, and `stop-process` for long-running GPU training/inference jobs (they survive service restarts and stop cleanly by process group).
5. Save persistent data in `/workspace` (per-pod) or in a shared rigpod volume (`create-volume`). Fetch needed outputs before calling `delete-pod`, which permanently deletes the container and `/workspace` (shared volumes are preserved).
6. For scale-to-zero inference across multiple models on one GPU, define serverless endpoints (`create-endpoint` with `workerMode: "http"` or `"sdk"`), submit jobs via `run-job` (optionally with `waitSeconds` up to 45s), poll/stream with `get-job` (with optional `sinceSeq`), and cancel with `cancel-job`. Idle scale-to-zero workers are automatically preempted when a pod or competing endpoint needs the GPU.
"""


def _format_result(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=False)


class _RigpodMCPServer(MCPServer):
    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        """Call a tool. The SDK's argument errors quote the rejected value, so replace them."""
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as exc:
            cause = exc.__cause__
            if not isinstance(cause, ValidationError):
                raise
            schema = next(t.input_schema for t in await self.list_tools() if t.name == name)
            errors = describe_validation_errors(cause.errors(), schema.get("properties", {}))
        raise ToolError(f"[validation_error] {summarize(errors)}")


def build_mcp_server(
    client: RigpodClient | None = None,
    *,
    config: RigpodConfig | None = None,
) -> MCPServer:
    cfg = config or RigpodConfig.load()
    api = client or RigpodClient(cfg.socket_path)

    # Tool annotations are advisory hints that clients may use to ask for approval. Anything that can
    # run caller-chosen code, or discard or overwrite state, is marked destructive; anything whose
    # containers can reach the network is marked open-world.
    server = _RigpodMCPServer(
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
            raise ToolError(f"[{exc.code}] {exc.message}") from exc

    # ------------------------------------------------------------------
    # Capacity & Pods
    # ------------------------------------------------------------------

    @server.tool(
        name="get-capacity",
        description="Inspect host CPU, RAM, disk space, NVIDIA GPUs (with VRAM usage, external processes, CDI support, exclusive/shared allocations), queued pods, and Docker status.",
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
            "Create and provision a new pod (or enqueue it when `queueIfBusy: true` and GPUs are busy). "
            "Provide `image` and/or a saved `templateId`. Supports `gpuShared`, `autoStopAfterMinutes`, "
            "`enableSsh`, `enableJupyter`, shared `volumes` (`[{volumeId, mountPath, readOnly}]`), "
            "`secretNames`, and `registryId`. Returns immediately in PROVISIONING or QUEUED state; "
            "poll `get-pod` for progress and RUNNING status. `secretNames` replaces the template's list (`[]` for none) "
            "and is required when `image` differs from a template that attaches secrets."
        ),
        annotations=ToolAnnotations(
            title="Create Pod",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def create_pod(
        name: str,
        image: str | None = None,
        templateId: str | None = None,
        gpuCount: int | None = None,
        gpuIds: list[str] | None = None,
        gpuShared: bool | None = None,
        queueIfBusy: bool = False,
        command: list[str] | None = None,
        keepAlive: bool | None = None,
        env: dict[str, str] | None = None,
        ports: list[str] | None = None,
        shmSizeMb: int | None = None,
        memoryLimitMb: int | None = None,
        cpuCount: float | None = None,
        workdir: str | None = None,
        autoStopAfterMinutes: int | None = None,
        enableSsh: bool | None = None,
        sshPublicKey: str | None = None,
        enableJupyter: bool | None = None,
        volumes: list[dict[str, Any]] | None = None,
        secretNames: list[str] | None = None,
        registryId: str | None = None,
        requestKey: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "name": name,
            "queueIfBusy": queueIfBusy,
        }
        optional_fields = {
            "image": image,
            "templateId": templateId,
            "gpuCount": gpuCount,
            "gpuIds": gpuIds,
            "gpuShared": gpuShared,
            "command": command,
            "keepAlive": keepAlive,
            "env": env,
            "ports": ports,
            "shmSizeMb": shmSizeMb,
            "memoryLimitMb": memoryLimitMb,
            "cpuCount": cpuCount,
            "workdir": workdir,
            "autoStopAfterMinutes": autoStopAfterMinutes,
            "enableSsh": enableSsh,
            "sshPublicKey": sshPublicKey,
            "enableJupyter": enableJupyter,
            "volumes": volumes,
            "secretNames": secretNames,
            "registryId": registryId,
            "requestKey": requestKey,
        }
        for k, v in optional_fields.items():
            if v is not None:
                payload[k] = v
        return await _call("POST", "/v1/pods", json_body=payload)

    @server.tool(
        name="list-pods",
        description="List all rigpod pods, optionally filtered by status (QUEUED, PROVISIONING, STARTING, RUNNING, EXITED, ERROR). Environment values are redacted.",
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
        description="Get full status, queue position, image pull progress, GPU health, auto-stop deadline, port mappings, SSH/Jupyter access info, and workspace details for a pod.",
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
        name="update-pod",
        description=(
            "Update a pod's configuration. Live fields (`name`, `autoStopAfterMinutes`, `clearAutoStop`) apply immediately. "
            "Container-spec changes (`image`, `env`, `ports`, `gpuCount`, `gpuShared`, `volumes`, `secretNames`, etc.) "
            "require `recreate: true` (loses container-disk changes while preserving `/workspace` and shared volumes). "
            "Changing `image` on a pod with secrets also requires `secretNames`, to confirm which ones the new image receives."
        ),
        annotations=ToolAnnotations(
            title="Update Pod",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def update_pod(
        podId: str,
        name: str | None = None,
        image: str | None = None,
        gpuCount: int | None = None,
        gpuIds: list[str] | None = None,
        gpuShared: bool | None = None,
        command: list[str] | None = None,
        keepAlive: bool | None = None,
        env: dict[str, str] | None = None,
        ports: list[str] | None = None,
        shmSizeMb: int | None = None,
        memoryLimitMb: int | None = None,
        cpuCount: float | None = None,
        workdir: str | None = None,
        autoStopAfterMinutes: int | None = None,
        clearAutoStop: bool = False,
        enableSsh: bool | None = None,
        sshPublicKey: str | None = None,
        enableJupyter: bool | None = None,
        volumes: list[dict[str, Any]] | None = None,
        secretNames: list[str] | None = None,
        registryId: str | None = None,
        recreate: bool = False,
        startAfterUpdate: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "clearAutoStop": clearAutoStop,
            "recreate": recreate,
            "startAfterUpdate": startAfterUpdate,
        }
        optional_fields = {
            "name": name,
            "image": image,
            "gpuCount": gpuCount,
            "gpuIds": gpuIds,
            "gpuShared": gpuShared,
            "command": command,
            "keepAlive": keepAlive,
            "env": env,
            "ports": ports,
            "shmSizeMb": shmSizeMb,
            "memoryLimitMb": memoryLimitMb,
            "cpuCount": cpuCount,
            "workdir": workdir,
            "autoStopAfterMinutes": autoStopAfterMinutes,
            "enableSsh": enableSsh,
            "sshPublicKey": sshPublicKey,
            "enableJupyter": enableJupyter,
            "volumes": volumes,
            "secretNames": secretNames,
            "registryId": registryId,
        }
        for k, v in optional_fields.items():
            if v is not None:
                payload[k] = v
        return await _call("PATCH", f"/v1/pods/{podId}", json_body=payload)

    @server.tool(
        name="start-pod",
        description=(
            "Start a stopped pod, reacquiring its GPU(s) (or enqueuing with `queueIfBusy: true`). "
            "Refuses if container recreation is needed (which loses container-disk changes while preserving /workspace) "
            "unless `recreateIfMissing: true` is passed."
        ),
        annotations=ToolAnnotations(
            title="Start Pod",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=True,
        ),
    )
    async def start_pod(
        podId: str,
        gpuIds: list[str] | None = None,
        gpuShared: bool | None = None,
        queueIfBusy: bool = False,
        recreateIfMissing: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "queueIfBusy": queueIfBusy,
            "recreateIfMissing": recreateIfMissing,
        }
        if gpuIds is not None:
            payload["gpuIds"] = gpuIds
        if gpuShared is not None:
            payload["gpuShared"] = gpuShared
        return await _call("POST", f"/v1/pods/{podId}/start", json_body=payload)

    @server.tool(
        name="stop-pod",
        description="Stop a running (or queued) pod, interrupting running processes and releasing its GPU(s). Keeps the container disk and /workspace intact, and promotes queued pods if GPUs free up.",
        annotations=ToolAnnotations(
            title="Stop Pod",
            read_only_hint=False,
            destructive_hint=True,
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
        description="Permanently delete a pod, its Docker container, and its private /workspace directory, releasing any reserved GPUs. Shared volumes are preserved. Fetch needed results first.",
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

    # ------------------------------------------------------------------
    # Exec, Logs, and Detached Processes
    # ------------------------------------------------------------------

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
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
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
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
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

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------

    @server.tool(
        name="create-template",
        description="Save a reusable pod blueprint (image, GPU count/sharing, ports, env, secrets, SSH/Jupyter, auto-stop) that can be passed as `templateId` to `create-pod`.",
        annotations=ToolAnnotations(
            title="Create Template",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def create_template(
        name: str,
        image: str,
        description: str | None = None,
        gpuCount: int = 1,
        gpuShared: bool = False,
        command: list[str] | None = None,
        keepAlive: bool = True,
        env: dict[str, str] | None = None,
        ports: list[str] | None = None,
        shmSizeMb: int | None = None,
        memoryLimitMb: int | None = None,
        cpuCount: float | None = None,
        workdir: str = "/workspace",
        autoStopAfterMinutes: int | None = None,
        enableSsh: bool = False,
        enableJupyter: bool = False,
        secretNames: list[str] | None = None,
        registryId: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "name": name,
            "image": image,
            "gpuCount": gpuCount,
            "gpuShared": gpuShared,
            "keepAlive": keepAlive,
            "workdir": workdir,
            "enableSsh": enableSsh,
            "enableJupyter": enableJupyter,
        }
        for k, v in {
            "description": description,
            "command": command,
            "env": env,
            "ports": ports,
            "shmSizeMb": shmSizeMb,
            "memoryLimitMb": memoryLimitMb,
            "cpuCount": cpuCount,
            "autoStopAfterMinutes": autoStopAfterMinutes,
            "secretNames": secretNames,
            "registryId": registryId,
        }.items():
            if v is not None:
                payload[k] = v
        return await _call("POST", "/v1/templates", json_body=payload)

    @server.tool(
        name="list-templates",
        description="List all saved pod templates (environment values are redacted).",
        annotations=ToolAnnotations(
            title="List Templates",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_templates() -> str:
        return await _call("GET", "/v1/templates")

    @server.tool(
        name="get-template",
        description="Get details of a saved pod template by ID or name.",
        annotations=ToolAnnotations(
            title="Get Template",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_template(templateId: str) -> str:
        return await _call("GET", f"/v1/templates/{templateId}")

    @server.tool(
        name="delete-template",
        description="Delete a saved pod template by ID or name.",
        annotations=ToolAnnotations(
            title="Delete Template",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_template(templateId: str) -> str:
        return await _call("DELETE", f"/v1/templates/{templateId}")

    # ------------------------------------------------------------------
    # Shared Volumes
    # ------------------------------------------------------------------

    @server.tool(
        name="create-volume",
        description="Create a named persistent shared volume inside rigpod's data root that can be mounted into one or more pods (e.g. datasets, model caches, checkpoints).",
        annotations=ToolAnnotations(
            title="Create Shared Volume",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def create_volume(name: str, description: str | None = None) -> str:
        payload: dict[str, Any] = {"name": name}
        if description is not None:
            payload["description"] = description
        return await _call("POST", "/v1/volumes", json_body=payload)

    @server.tool(
        name="list-volumes",
        description="List all named rigpod shared volumes and which pods reference them.",
        annotations=ToolAnnotations(
            title="List Shared Volumes",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_volumes() -> str:
        return await _call("GET", "/v1/volumes")

    @server.tool(
        name="get-volume",
        description="Get details for a shared volume by ID or name, optionally computing disk usage.",
        annotations=ToolAnnotations(
            title="Get Shared Volume",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_volume(volumeId: str, includeSize: bool = False) -> str:
        params = {"includeSize": "true"} if includeSize else None
        return await _call("GET", f"/v1/volumes/{volumeId}", params=params)

    @server.tool(
        name="delete-volume",
        description="Permanently delete a shared volume and its files. Refuses if any pod still references the volume.",
        annotations=ToolAnnotations(
            title="Delete Shared Volume",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_volume(volumeId: str) -> str:
        return await _call("DELETE", f"/v1/volumes/{volumeId}")

    # ------------------------------------------------------------------
    # Secrets
    # ------------------------------------------------------------------

    @server.tool(
        name="create-secret",
        description=(
            "Create or update a named secret encrypted at rest (an existing value is overwritten). The value passes "
            "through this conversation, so prefer asking the user to run `rigpod secrets set NAME` on the GPU host, "
            "which prompts privately. Attach secrets via `secretNames`; values are never returned."
        ),
        annotations=ToolAnnotations(
            title="Create or Update Secret",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def create_secret(
        name: str, value: str, description: str | None = None
    ) -> str:
        payload: dict[str, Any] = {"name": name, "value": value}
        if description is not None:
            payload["description"] = description
        return await _call("POST", "/v1/secrets", json_body=payload)

    @server.tool(
        name="list-secrets",
        description="List stored secret names and metadata (secret values are never returned).",
        annotations=ToolAnnotations(
            title="List Secrets",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_secrets() -> str:
        return await _call("GET", "/v1/secrets")

    @server.tool(
        name="delete-secret",
        description="Delete a stored secret by name.",
        annotations=ToolAnnotations(
            title="Delete Secret",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_secret(name: str) -> str:
        return await _call("DELETE", f"/v1/secrets/{name}")

    # ------------------------------------------------------------------
    # Private Container Registries
    # ------------------------------------------------------------------

    @server.tool(
        name="create-registry",
        description=(
            "Save private container registry credentials (encrypted at rest) for pulling private images. The password "
            "passes through this conversation, so prefer asking the user to run `rigpod registries add` on the GPU "
            "host, which prompts privately. Passwords are never returned."
        ),
        annotations=ToolAnnotations(
            title="Create Registry Credential",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def create_registry(
        name: str, server: str, username: str, password: str
    ) -> str:
        return await _call(
            "POST",
            "/v1/registries",
            json_body={
                "name": name,
                "server": server,
                "username": username,
                "password": password,
            },
        )

    @server.tool(
        name="list-registries",
        description="List saved private container registries (passwords are never returned).",
        annotations=ToolAnnotations(
            title="List Registries",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_registries() -> str:
        return await _call("GET", "/v1/registries")

    @server.tool(
        name="delete-registry",
        description="Delete a saved private container registry credential by ID or name.",
        annotations=ToolAnnotations(
            title="Delete Registry Credential",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_registry(registryId: str) -> str:
        return await _call("DELETE", f"/v1/registries/{registryId}")

    # ------------------------------------------------------------------
    # Step 4: Serverless Endpoints & Jobs (10 tools)
    # ------------------------------------------------------------------

    @server.tool(
        name="create-endpoint",
        description=(
            "Create a local serverless GPU/CPU endpoint that auto-scales workers on demand and scales to zero "
            "when idle to reclaim VRAM. Supports `workerMode: 'http'` (standard HTTP inference server) and "
            "`workerMode: 'sdk'` (unmodified serverless worker SDK images). Attach a shared volume for model caches."
        ),
        annotations=ToolAnnotations(
            title="Create Serverless Endpoint",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def create_endpoint(
        name: str,
        image: str | None = None,
        templateId: str | None = None,
        description: str | None = None,
        workerMode: str = "sdk",
        gpuCount: int | None = None,
        gpuShared: bool | None = None,
        command: list[str] | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        secretNames: list[str] | None = None,
        volumes: list[dict[str, Any]] | None = None,
        registryId: str | None = None,
        shmSizeMb: int | None = None,
        memoryLimitMb: int | None = None,
        cpuCount: float | None = None,
        httpPort: int = 8000,
        httpHealthPath: str = "/health",
        httpInvokePath: str = "/invoke",
        httpEnvelope: str = "raw",
        minWorkers: int = 0,
        maxWorkers: int = 1,
        idleTimeoutSeconds: int = 120,
        startupTimeoutSeconds: int = 600,
        executionTimeoutSeconds: int = 600,
        maxRetries: int = 0,
    ) -> str:
        payload: dict[str, Any] = {
            "name": name,
            "workerMode": workerMode,
            "httpPort": httpPort,
            "httpHealthPath": httpHealthPath,
            "httpInvokePath": httpInvokePath,
            "httpEnvelope": httpEnvelope,
            "minWorkers": minWorkers,
            "maxWorkers": maxWorkers,
            "idleTimeoutSeconds": idleTimeoutSeconds,
            "startupTimeoutSeconds": startupTimeoutSeconds,
            "executionTimeoutSeconds": executionTimeoutSeconds,
            "maxRetries": maxRetries,
        }
        for k, v in {
            "image": image,
            "templateId": templateId,
            "description": description,
            "gpuCount": gpuCount,
            "gpuShared": gpuShared,
            "command": command,
            "workdir": workdir,
            "env": env,
            "secretNames": secretNames,
            "volumes": volumes,
            "registryId": registryId,
            "shmSizeMb": shmSizeMb,
            "memoryLimitMb": memoryLimitMb,
            "cpuCount": cpuCount,
        }.items():
            if v is not None:
                payload[k] = v
        return await _call("POST", "/v1/endpoints", json_body=payload)

    @server.tool(
        name="list-endpoints",
        description="List all local serverless endpoints with live worker counts, queue depth, and health status.",
        annotations=ToolAnnotations(
            title="List Serverless Endpoints",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_endpoints() -> str:
        return await _call("GET", "/v1/endpoints")

    @server.tool(
        name="get-endpoint",
        description="Get full configuration (env redacted), live worker summaries, and queue/job health for a serverless endpoint.",
        annotations=ToolAnnotations(
            title="Get Serverless Endpoint",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_endpoint(endpointId: str) -> str:
        return await _call("GET", f"/v1/endpoints/{endpointId}")

    @server.tool(
        name="update-endpoint",
        description="Update a serverless endpoint's scaling limits, timeouts, image/env, or reset UNHEALTHY state. Spec changes bump configVersion and drain/replace workers cleanly. Changing `image` on an endpoint with secrets also requires `secretNames`, to confirm which ones the new image receives.",
        annotations=ToolAnnotations(
            title="Update Serverless Endpoint",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def update_endpoint(
        endpointId: str,
        name: str | None = None,
        description: str | None = None,
        image: str | None = None,
        workerMode: str | None = None,
        gpuCount: int | None = None,
        gpuShared: bool | None = None,
        command: list[str] | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        secretNames: list[str] | None = None,
        volumes: list[dict[str, Any]] | None = None,
        registryId: str | None = None,
        minWorkers: int | None = None,
        maxWorkers: int | None = None,
        idleTimeoutSeconds: int | None = None,
        startupTimeoutSeconds: int | None = None,
        executionTimeoutSeconds: int | None = None,
        maxRetries: int | None = None,
        resetHealth: bool = False,
    ) -> str:
        payload: dict[str, Any] = {"resetHealth": resetHealth}
        for k, v in {
            "name": name,
            "description": description,
            "image": image,
            "workerMode": workerMode,
            "gpuCount": gpuCount,
            "gpuShared": gpuShared,
            "command": command,
            "workdir": workdir,
            "env": env,
            "secretNames": secretNames,
            "volumes": volumes,
            "registryId": registryId,
            "minWorkers": minWorkers,
            "maxWorkers": maxWorkers,
            "idleTimeoutSeconds": idleTimeoutSeconds,
            "startupTimeoutSeconds": startupTimeoutSeconds,
            "executionTimeoutSeconds": executionTimeoutSeconds,
            "maxRetries": maxRetries,
        }.items():
            if v is not None:
                payload[k] = v
        return await _call("PATCH", f"/v1/endpoints/{endpointId}", json_body=payload)

    @server.tool(
        name="delete-endpoint",
        description="Delete a serverless endpoint, cancel its queued jobs, stop/remove all its workers, and release their GPUs.",
        annotations=ToolAnnotations(
            title="Delete Serverless Endpoint",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    async def delete_endpoint(endpointId: str) -> str:
        return await _call("DELETE", f"/v1/endpoints/{endpointId}")

    @server.tool(
        name="run-job",
        description=(
            "Submit a JSON job to a serverless endpoint. Returns immediately in IN_QUEUE state by default, "
            "or waits up to `waitSeconds` (max 45s) for synchronous completion. Pass `requestKey` for idempotent retries."
        ),
        annotations=ToolAnnotations(
            title="Run Serverless Job",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    async def run_job(
        endpointId: str,
        input: Any = None,
        waitSeconds: int | None = None,
        executionTimeoutSeconds: int | None = None,
        requestKey: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {"input": {} if input is None else input}
        if waitSeconds is not None:
            payload["waitSeconds"] = waitSeconds
        if executionTimeoutSeconds is not None:
            payload["executionTimeoutSeconds"] = executionTimeoutSeconds
        if requestKey is not None:
            payload["requestKey"] = requestKey
        return await _call("POST", f"/v1/endpoints/{endpointId}/run", json_body=payload)

    @server.tool(
        name="get-job",
        description=(
            "Inspect a serverless job's status, progress, bounded output (truncated at `maxOutputChars` for context safety), "
            "error, and optional incremental stream chunks (pass `sinceSeq: 0` then `nextSinceSeq`)."
        ),
        annotations=ToolAnnotations(
            title="Get Serverless Job",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def get_job(
        endpointId: str,
        jobId: str,
        sinceSeq: int | None = None,
        maxOutputChars: int = 32768,
    ) -> str:
        params: dict[str, Any] = {"maxOutputChars": maxOutputChars}
        if sinceSeq is not None:
            params["sinceSeq"] = sinceSeq
        return await _call("GET", f"/v1/endpoints/{endpointId}/jobs/{jobId}", params=params)

    @server.tool(
        name="list-jobs",
        description="List recent jobs on a serverless endpoint, optionally filtered by status (IN_QUEUE, IN_PROGRESS, COMPLETED, FAILED, CANCELLED, TIMED_OUT).",
        annotations=ToolAnnotations(
            title="List Serverless Jobs",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def list_jobs(
        endpointId: str,
        status: str | None = None,
        limit: int = 50,
    ) -> str:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        return await _call("GET", f"/v1/endpoints/{endpointId}/jobs", params=params)

    @server.tool(
        name="cancel-job",
        description="Cancel a queued or running serverless job (signals the worker's stop channel and recycles unresponsive workers after grace timeout).",
        annotations=ToolAnnotations(
            title="Cancel Serverless Job",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def cancel_job(endpointId: str, jobId: str) -> str:
        return await _call("POST", f"/v1/endpoints/{endpointId}/jobs/{jobId}/cancel")

    @server.tool(
        name="purge-endpoint-queue",
        description="Cancel all IN_QUEUE jobs on a serverless endpoint without interrupting currently running jobs.",
        annotations=ToolAnnotations(
            title="Purge Endpoint Queue",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    async def purge_endpoint_queue(endpointId: str) -> str:
        return await _call("POST", f"/v1/endpoints/{endpointId}/purge-queue")

    return server


def run_mcp_stdio(socket_path: Path | None = None) -> None:
    cfg = RigpodConfig.load()
    if socket_path is not None:
        cfg.socket_path = socket_path
    server = build_mcp_server(config=cfg)
    server.run(transport="stdio")
