"""Command-line interface for rigpod."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import click

from rigpod import __version__
from rigpod.api import run_server
from rigpod.client import RigpodClient
from rigpod.config import RigpodConfig
from rigpod.doctor import run_doctor
from rigpod.errors import RigpodError
from rigpod.mcp_server import run_mcp_stdio
from rigpod.remote import RemoteSetupError, inspect_remote_target, render_instructions


def _print_json(data: Any) -> None:
    click.echo(json.dumps(data, indent=2, sort_keys=False))


def _client_from_ctx(ctx: click.Context) -> RigpodClient:
    cfg: RigpodConfig = ctx.obj["config"]
    return RigpodClient(cfg.socket_path)


def _handle_api_call(fn, *args, **kwargs) -> Any:
    try:
        return fn(*args, **kwargs)
    except RigpodError as exc:
        click.echo(f"Error [{exc.code}]: {exc.message}", err=True)
        if exc.details.get("requiresSecretNames"):
            click.echo("Use --secret NAME for each secret to keep, or --no-secrets.", err=True)
        sys.exit(1)


def _parse_env_pairs(env_pairs: tuple[str, ...]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in env_pairs:
        if "=" not in item:
            # Don't repeat the item: it may be a bare credential.
            click.echo("Invalid --env; expected KEY=VALUE", err=True)
            sys.exit(2)
        k, v = item.split("=", 1)
        env[k] = v
    return env


def _parse_volume_specs(specs: tuple[str, ...]) -> list[dict[str, Any]]:
    """Parse `<volume-id-or-name>:<mount-path>[:ro|rw]`."""
    out: list[dict[str, Any]] = []
    for item in specs:
        parts = item.split(":")
        if len(parts) < 2 or len(parts) > 3:
            click.echo(
                f"Invalid --volume {item!r}; expected <volume>:<mount_path>[:ro|rw]",
                err=True,
            )
            sys.exit(2)
        vol_id, mpath = parts[0], parts[1]
        mode = parts[2].lower() if len(parts) == 3 else "rw"
        if mode not in ("ro", "rw"):
            click.echo(f"Invalid --volume mode {parts[2]!r}; expected ro or rw", err=True)
            sys.exit(2)
        out.append({"volumeId": vol_id, "mountPath": mpath, "readOnly": mode == "ro"})
    return out


def _set_secret_names(
    payload: dict[str, Any], secret_names: tuple[str, ...], no_secrets: bool
) -> None:
    """Send an explicit secret list only when asked to; leaving it out inherits."""
    if secret_names and no_secrets:
        click.echo("Use either --secret or --no-secrets, not both", err=True)
        sys.exit(2)
    if secret_names or no_secrets:
        payload["secretNames"] = list(secret_names)


def _warn_visible_credential(option: str) -> None:
    click.echo(
        f"Warning: {option} leaves the value in your shell history and visible to other users "
        f"while the command runs. Omit it to be prompted, or use {option}-stdin.",
        err=True,
    )


@click.group()
@click.version_option(version=__version__)
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to rigpod config.toml",
)
@click.option(
    "--socket",
    "socket_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Override Unix socket path",
)
@click.pass_context
def main(ctx: click.Context, config_path: Path | None, socket_path: Path | None) -> None:
    """rigpod: run local Linux GPU pods via MCP and CLI."""
    cfg = RigpodConfig.load(config_path)
    if socket_path is not None:
        cfg.socket_path = socket_path
    ctx.ensure_object(dict)
    ctx.obj["config"] = cfg


@main.command()
@click.option("--log-level", default="info", show_default=True)
@click.pass_context
def serve(ctx: click.Context, log_level: str) -> None:
    """Run the rigpod control-plane service on its private Unix socket."""
    cfg: RigpodConfig = ctx.obj["config"]
    click.echo(
        f"Starting rigpod {__version__} on unix://{cfg.socket_path} (data={cfg.data_root})",
        err=True,
    )
    try:
        run_server(cfg, log_level=log_level)
    except RuntimeError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


@main.command()
@click.pass_context
def mcp(ctx: click.Context) -> None:
    """Run the rigpod MCP server over stdio."""
    cfg: RigpodConfig = ctx.obj["config"]
    run_mcp_stdio(socket_path=cfg.socket_path)


@main.command()
@click.option("--no-gpu-test", is_flag=True, help="Skip running the throwaway GPU container test")
@click.option("--json", "as_json", is_flag=True, help="Output JSON")
@click.pass_context
def doctor(ctx: click.Context, no_gpu_test: bool, as_json: bool) -> None:
    """Check Docker, NVIDIA driver, CDI, disk, SELinux, and systemd user lingering."""
    cfg: RigpodConfig = ctx.obj["config"]
    results = run_doctor(cfg, run_gpu_container_test=not no_gpu_test)
    if as_json:
        _print_json([r.__dict__ for r in results])
    else:
        icons = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
        for r in results:
            click.echo(f"{icons.get(r.status, '[????]')} {r.name}: {r.detail}")
            if r.fix:
                click.echo(f"       Fix: {r.fix}")
    if any(r.status == "fail" for r in results):
        sys.exit(1)


@main.command("install-service")
@click.option("--print-only", is_flag=True, help="Print unit file without writing it")
@click.pass_context
def install_service(ctx: click.Context, print_only: bool) -> None:
    """Install a systemd user service unit for `rigpod serve`."""
    rigpod_bin = shutil.which("rigpod")
    exec_start = f"{rigpod_bin} serve" if rigpod_bin else f"{sys.executable} -m rigpod serve"
    unit_content = f"""\
[Unit]
Description=rigpod local GPU pod service
After=network-online.target docker.service

[Service]
Type=simple
ExecStart={exec_start}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
"""
    if print_only:
        click.echo(unit_content, nl=False)
        return
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_path = unit_dir / "rigpod.service"
    unit_path.write_text(unit_content, encoding="utf-8")
    click.echo(f"Wrote {unit_path}")
    click.echo("Enable and start with:")
    click.echo("  systemctl --user daemon-reload")
    click.echo("  systemctl --user enable --now rigpod")


@main.command("remote-setup")
@click.option("--alias", default=None, help="SSH alias to use on the laptop  [default: ssh_host, then gpu]")
@click.pass_context
def remote_setup(ctx: click.Context, alias: str | None) -> None:
    """Show how to reach this server from anywhere over Tailscale (changes nothing)."""
    cfg: RigpodConfig = ctx.obj["config"]
    try:
        target = inspect_remote_target(alias, cfg.ssh_host)
    except RemoteSetupError as exc:
        click.echo(f"[FAIL] {exc}", err=True)
        click.echo(f"       Fix: {exc.fix}", err=True)
        sys.exit(1)
    click.echo(render_instructions(target), nl=False)


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Output raw JSON")
@click.pass_context
def capacity(ctx: click.Context, as_json: bool) -> None:
    """Show host CPU, RAM, GPU, queue, and disk capacity."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/capacity")
    if as_json:
        _print_json(data)
        return
    click.echo(
        f"Host: {data['hostname']}  CPUs: {data['cpuCount']}  "
        f"RAM: {data['memoryAvailableMb']}/{data['memoryTotalMb']} MB free"
    )
    click.echo(
        f"Docker: {'ok ' + (data.get('dockerVersion') or '') if data['dockerAvailable'] else 'unavailable'}  "
        f"CDI: {'yes' if data['cdiAvailable'] else 'no'}  "
        f"Pods: {data['activePodCount']} active, {data.get('queuedPodCount', 0)} queued / {data['totalPodCount']} total  "
        f"Serverless: {data.get('endpointCount', 0)} endpoints, {data.get('activeWorkerCount', 0)} workers"
    )
    dd = data["dataDisk"]
    click.echo(f"Data disk ({dd['path']}): {dd['freeGb']} GB free / {dd['totalGb']} GB total")
    if data.get("dockerDisk"):
        dk = data["dockerDisk"]
        click.echo(f"Docker disk ({dk['path']}): {dk['freeGb']} GB free / {dk['totalGb']} GB total")
    gpus = data.get("gpus") or []
    if not gpus:
        click.echo("GPUs: none detected")
    else:
        reclaim = data.get("reclaimableGpuCount", 0)
        reclaim_note = f", {reclaim} reclaimable" if reclaim else ""
        click.echo(f"GPUs ({data['freeGpuCount']}/{data['totalGpuCount']} free{reclaim_note}):")
        for g in gpus:
            mode = g.get("sharingMode") or "free"
            holders = list(g.get("allocatedPodIds") or []) + list(g.get("allocatedWorkerIds") or [])
            alloc = f"{mode} ({', '.join(holders)})" if holders else "free"
            if g.get("reclaimable"):
                alloc += " [reclaimable]"
            ext = f" ext_procs={len(g['externalProcesses'])}" if g.get("externalProcesses") else ""
            click.echo(
                f"  [{g['index']}] {g['name']} ({g['uuid']}) "
                f"{g['memoryUsedMb']}/{g['memoryTotalMb']} MB used, {alloc}{ext}"
            )


# ------------------------------------------------------------------
# Pods
# ------------------------------------------------------------------


@main.group()
def pods() -> None:
    """Manage pods (create, list, get, update, start, stop, delete)."""


@pods.command("list")
@click.option("--status", default=None, help="Filter by pod status")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_list(ctx: click.Context, status: str | None, as_json: bool) -> None:
    """List all pods."""
    client = _client_from_ctx(ctx)
    params = {"status": status} if status else None
    data = _handle_api_call(client.request_sync, "GET", "/v1/pods", params=params)
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No pods.")
        return
    for p in data:
        gpus = len(p.get("assignedGpuIds") or [])
        sh = "/shared" if p.get("gpuShared") else ""
        q = f" q#{p['queuePosition']}" if p.get("queuePosition") else ""
        click.echo(
            f"{p['podId']}  {p['name']:<20}  {p['status']:<12}{q}  gpus={gpus}{sh}  image={p['image']}"
        )


@pods.command("create")
@click.option("--name", required=True)
@click.option("--image", default=None, help="Container image (optional if --template is used)")
@click.option("--template", "template_id", default=None, help="Saved template ID or name")
@click.option("--gpu-count", default=None, type=int)
@click.option("--gpu-id", "gpu_ids", multiple=True, help="Explicit GPU UUID (repeatable)")
@click.option("--gpu-shared", is_flag=True, default=None, help="Allow sharing GPU with other shared pods")
@click.option("--queue-if-busy", is_flag=True, help="Enqueue in FIFO queue if GPU is busy")
@click.option("--keep-alive", is_flag=True, default=None, help="Keep pod alive if image exits immediately")
@click.option("--env", "env_pairs", multiple=True, help="KEY=VALUE (repeatable)")
@click.option("--port", "ports", multiple=True, help="Port spec e.g. 8888/http (repeatable)")
@click.option("--volume", "volumes", multiple=True, help="<vol>:<mount_path>[:ro|rw] (repeatable)")
@click.option("--secret", "secret_names", multiple=True, help="Attach stored secret (repeatable; replaces the template's)")
@click.option("--no-secrets", is_flag=True, help="Attach no secrets, not even inherited ones")
@click.option("--registry", "registry_id", default=None, help="Private registry ID or name")
@click.option("--ssh", "enable_ssh", is_flag=True, default=None, help="Enable SSH daemon on port 22")
@click.option("--ssh-public-key", default=None, help="Authorized OpenSSH public key line")
@click.option("--jupyter", "enable_jupyter", is_flag=True, default=None, help="Enable Jupyter on port 8888")
@click.option("--auto-stop-minutes", type=int, default=None, help="Auto-stop pod after N minutes")
@click.option("--shm-mb", type=int, default=None)
@click.option("--mem-mb", type=int, default=None)
@click.option("--cpus", type=float, default=None)
@click.option("--workdir", default=None)
@click.option("--request-key", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1)
@click.pass_context
def pods_create(
    ctx: click.Context,
    name: str,
    image: str | None,
    template_id: str | None,
    gpu_count: int | None,
    gpu_ids: tuple[str, ...],
    gpu_shared: bool | None,
    queue_if_busy: bool,
    keep_alive: bool | None,
    env_pairs: tuple[str, ...],
    ports: tuple[str, ...],
    volumes: tuple[str, ...],
    secret_names: tuple[str, ...],
    no_secrets: bool,
    registry_id: str | None,
    enable_ssh: bool | None,
    ssh_public_key: str | None,
    enable_jupyter: bool | None,
    auto_stop_minutes: int | None,
    shm_mb: int | None,
    mem_mb: int | None,
    cpus: float | None,
    workdir: str | None,
    request_key: str | None,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Create a new pod."""
    payload: dict[str, Any] = {"name": name, "queueIfBusy": queue_if_busy}
    if image is not None:
        payload["image"] = image
    if template_id is not None:
        payload["templateId"] = template_id
    if gpu_count is not None:
        payload["gpuCount"] = gpu_count
    if gpu_ids:
        payload["gpuIds"] = list(gpu_ids)
    if gpu_shared is not None:
        payload["gpuShared"] = gpu_shared
    if keep_alive is not None:
        payload["keepAlive"] = keep_alive
    if env_pairs:
        payload["env"] = _parse_env_pairs(env_pairs)
    if ports:
        payload["ports"] = list(ports)
    if volumes:
        payload["volumes"] = _parse_volume_specs(volumes)
    _set_secret_names(payload, secret_names, no_secrets)
    if registry_id is not None:
        payload["registryId"] = registry_id
    if enable_ssh is not None:
        payload["enableSsh"] = enable_ssh
    if ssh_public_key is not None:
        payload["sshPublicKey"] = ssh_public_key
    if enable_jupyter is not None:
        payload["enableJupyter"] = enable_jupyter
    if auto_stop_minutes is not None:
        payload["autoStopAfterMinutes"] = auto_stop_minutes
    if command:
        payload["command"] = list(command)
    if shm_mb is not None:
        payload["shmSizeMb"] = shm_mb
    if mem_mb is not None:
        payload["memoryLimitMb"] = mem_mb
    if cpus is not None:
        payload["cpuCount"] = cpus
    if workdir is not None:
        payload["workdir"] = workdir
    if request_key is not None:
        payload["requestKey"] = request_key

    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/pods", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        q = f" (queue position #{data['queuePosition']})" if data.get("queuePosition") else ""
        click.echo(f"Created pod {data['podId']} ({data['name']}) status={data['status']}{q}")
        for w in data.get("warnings") or []:
            click.echo(f"Warning: {w}", err=True)


@pods.command("update")
@click.argument("pod_id")
@click.option("--name", default=None)
@click.option("--image", default=None)
@click.option("--gpu-count", type=int, default=None)
@click.option("--gpu-shared/--gpu-exclusive", default=None)
@click.option("--env", "env_pairs", multiple=True, help="Replace pod env with KEY=VALUE pairs")
@click.option("--port", "ports", multiple=True)
@click.option("--volume", "volumes", multiple=True, help="<vol>:<mount_path>[:ro|rw]")
@click.option("--secret", "secret_names", multiple=True, help="Replace attached secrets (repeatable)")
@click.option("--no-secrets", is_flag=True, help="Detach all secrets")
@click.option("--auto-stop-minutes", type=int, default=None)
@click.option("--clear-auto-stop", is_flag=True)
@click.option("--recreate", is_flag=True, help="Confirm container recreation when changing container spec")
@click.option("--no-start", is_flag=True, help="Do not restart pod after recreation")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_update(
    ctx: click.Context,
    pod_id: str,
    name: str | None,
    image: str | None,
    gpu_count: int | None,
    gpu_shared: bool | None,
    env_pairs: tuple[str, ...],
    ports: tuple[str, ...],
    volumes: tuple[str, ...],
    secret_names: tuple[str, ...],
    no_secrets: bool,
    auto_stop_minutes: int | None,
    clear_auto_stop: bool,
    recreate: bool,
    no_start: bool,
    as_json: bool,
) -> None:
    """Update a pod's configuration (pass --recreate when changing container spec)."""
    payload: dict[str, Any] = {
        "clearAutoStop": clear_auto_stop,
        "recreate": recreate,
        "startAfterUpdate": not no_start,
    }
    if name is not None:
        payload["name"] = name
    if image is not None:
        payload["image"] = image
    if gpu_count is not None:
        payload["gpuCount"] = gpu_count
    if gpu_shared is not None:
        payload["gpuShared"] = gpu_shared
    if env_pairs:
        payload["env"] = _parse_env_pairs(env_pairs)
    if ports:
        payload["ports"] = list(ports)
    if volumes:
        payload["volumes"] = _parse_volume_specs(volumes)
    _set_secret_names(payload, secret_names, no_secrets)
    if auto_stop_minutes is not None:
        payload["autoStopAfterMinutes"] = auto_stop_minutes

    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "PATCH", f"/v1/pods/{pod_id}", json_body=payload
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Updated pod {data['podId']} ({data['name']}) status={data['status']}")


@pods.command("get")
@click.argument("pod_id")
@click.option("--workspace-size", is_flag=True, help="Compute workspace disk usage via helper container")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_get(ctx: click.Context, pod_id: str, workspace_size: bool, as_json: bool) -> None:
    """Get details for a pod."""
    client = _client_from_ctx(ctx)
    params = {"includeWorkspaceSize": "true"} if workspace_size else None
    data = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_id}", params=params)
    _print_json(data)


@pods.command("start")
@click.argument("pod_id")
@click.option("--gpu-id", "gpu_ids", multiple=True)
@click.option("--gpu-shared/--gpu-exclusive", default=None)
@click.option("--queue-if-busy", is_flag=True)
@click.option("--recreate-if-missing", is_flag=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_start(
    ctx: click.Context,
    pod_id: str,
    gpu_ids: tuple[str, ...],
    gpu_shared: bool | None,
    queue_if_busy: bool,
    recreate_if_missing: bool,
    as_json: bool,
) -> None:
    """Start a stopped pod."""
    payload: dict[str, Any] = {
        "queueIfBusy": queue_if_busy,
        "recreateIfMissing": recreate_if_missing,
    }
    if gpu_ids:
        payload["gpuIds"] = list(gpu_ids)
    if gpu_shared is not None:
        payload["gpuShared"] = gpu_shared
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/pods/{pod_id}/start", json_body=payload
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(
            f"Started pod {data['podId']} status={data['status']} gpuHealthy={data.get('gpuHealthy')}"
        )


@pods.command("stop")
@click.argument("pod_id")
@click.option("--timeout", default=10, show_default=True, type=int)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_stop(ctx: click.Context, pod_id: str, timeout: int, as_json: bool) -> None:
    """Stop a running or queued pod (releases GPUs, keeps container disk & /workspace)."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/pods/{pod_id}/stop", json_body={"timeoutSeconds": timeout}
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Stopped pod {data['podId']} status={data['status']}")


@pods.command("delete")
@click.argument("pod_id")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_delete(ctx: click.Context, pod_id: str, as_json: bool) -> None:
    """Delete a pod, its container, and its private /workspace."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "DELETE", f"/v1/pods/{pod_id}")
    if as_json:
        _print_json(data)
    else:
        click.echo(
            f"Deleted pod {data['podId']} ({data['name']}): "
            f"container={data['deletedContainer']} workspace={data['deletedWorkspace']} "
            f"released_gpus={len(data['releasedGpuIds'])}"
        )


# ------------------------------------------------------------------
# Exec, Logs, Processes, Shell, Copy
# ------------------------------------------------------------------


@main.command("exec")
@click.argument("pod_id")
@click.option("--timeout", default=25, show_default=True, type=int)
@click.option("--workdir", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def exec_cmd(
    ctx: click.Context,
    pod_id: str,
    timeout: int,
    workdir: str | None,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Run a short command (max 25s) inside a running pod."""
    payload: dict[str, Any] = {"command": list(command), "timeoutSeconds": timeout}
    if workdir:
        payload["workdir"] = workdir
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/pods/{pod_id}/exec", json_body=payload
    )
    if as_json:
        _print_json(data)
        return
    if data.get("output"):
        click.echo(data["output"], nl=False)
    if data.get("timedOut"):
        click.echo("\n[rigpod: command timed out and process group was killed]", err=True)
        sys.exit(124)
    rc = data.get("exitCode")
    if rc is not None and rc != 0:
        sys.exit(rc)


@main.command()
@click.argument("pod_id")
@click.option("--tail", default=200, show_default=True, type=int)
@click.option("--since", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def logs(ctx: click.Context, pod_id: str, tail: int, since: str | None, as_json: bool) -> None:
    """Show container logs for a pod."""
    params: dict[str, Any] = {"tail": tail}
    if since:
        params["since"] = since
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_id}/logs", params=params)
    if as_json:
        _print_json(data)
    else:
        click.echo(data.get("logs") or "")


@main.group()
def ps() -> None:
    """Manage long-running detached processes inside a pod."""


@ps.command("start")
@click.argument("pod_id")
@click.option("--name", default=None)
@click.option("--workdir", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def ps_start(
    ctx: click.Context,
    pod_id: str,
    name: str | None,
    workdir: str | None,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Start a detached long-running process inside a pod."""
    payload: dict[str, Any] = {"command": list(command)}
    if name:
        payload["name"] = name
    if workdir:
        payload["workdir"] = workdir
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/pods/{pod_id}/processes", json_body=payload
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(
            f"Started process {data['processId']} pid={data.get('pid')} status={data['status']}"
        )


@ps.command("list")
@click.argument("pod_id")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def ps_list(ctx: click.Context, pod_id: str, as_json: bool) -> None:
    """List processes in a pod."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_id}/processes")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No processes.")
        return
    for p in data:
        click.echo(
            f"{p['processId']}  {p['status']:<12}  pid={p.get('pid')}  exit={p.get('exitCode')}  cmd={p['command']}"
        )


@ps.command("get")
@click.argument("pod_id")
@click.argument("process_id")
@click.option("--tail", "tail_lines", default=100, show_default=True, type=int)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def ps_get(
    ctx: click.Context, pod_id: str, process_id: str, tail_lines: int, as_json: bool
) -> None:
    """Inspect a process and show its recent output."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync,
        "GET",
        f"/v1/pods/{pod_id}/processes/{process_id}",
        params={"tailLines": tail_lines},
    )
    if as_json:
        _print_json(data)
        return
    click.echo(
        f"{data['processId']}  status={data['status']}  pid={data.get('pid')}  exitCode={data.get('exitCode')}"
    )
    if data.get("outputTail"):
        click.echo("--- output ---")
        click.echo(data["outputTail"], nl=False)


@ps.command("stop")
@click.argument("pod_id")
@click.argument("process_id")
@click.option("--grace", default=5, show_default=True, type=int)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def ps_stop(
    ctx: click.Context, pod_id: str, process_id: str, grace: int, as_json: bool
) -> None:
    """Stop a running process (TERM then KILL to its process group)."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync,
        "POST",
        f"/v1/pods/{pod_id}/processes/{process_id}/stop",
        json_body={"graceSeconds": grace},
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(
            f"Process {data['processId']} status={data['status']} signal={data.get('signalSent')}"
        )


@main.command()
@click.argument("pod_id")
@click.option("--shell", "shell_bin", default=None, help="Shell binary (defaults to bash if present, else sh)")
@click.pass_context
def shell(ctx: click.Context, pod_id: str, shell_bin: str | None) -> None:
    """Open an interactive terminal inside a running pod (no SSH server needed in pod)."""
    client = _client_from_ctx(ctx)
    pod = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_id}")
    if pod["status"] != "RUNNING" or not pod.get("containerId"):
        click.echo(f"Pod {pod['podId']} is not RUNNING (status={pod['status']})", err=True)
        sys.exit(1)
    cid = pod["containerId"]
    workdir = pod.get("workdir") or "/workspace"
    if shell_bin:
        cmd = ["docker", "exec", "-it", "-w", workdir, cid, shell_bin]
    else:
        cmd = [
            "docker",
            "exec",
            "-it",
            "-w",
            workdir,
            cid,
            "sh",
            "-c",
            "if command -v bash >/dev/null 2>&1; then exec bash; else exec sh; fi",
        ]
    os.execvp("docker", cmd)


@main.command()
@click.argument("pod_id")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def jupyter(ctx: click.Context, pod_id: str, as_json: bool) -> None:
    """Print a pod's Jupyter sign-in link. It contains an access token, so don't share it."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_id}/jupyter-url")
    if as_json:
        _print_json(data)
        return
    if data.get("jupyterTunnelCommand"):
        click.echo("From another machine, first run this there and leave it open:")
        click.echo(f"  {data['jupyterTunnelCommand']}")
    click.echo(data["jupyterUrl"])


@main.command()
@click.argument("src")
@click.argument("dst")
@click.pass_context
def cp(ctx: click.Context, src: str, dst: str) -> None:
    """Copy files between the host and a pod (`<pod>:/path` -> local or local -> `<pod>:/path`)."""
    client = _client_from_ctx(ctx)

    def _resolve(arg: str) -> tuple[str, bool]:
        if ":" not in arg:
            return arg, False
        pod_ref, cpath = arg.split(":", 1)
        if not pod_ref or not cpath.startswith("/"):
            return arg, False
        pod = _handle_api_call(client.request_sync, "GET", f"/v1/pods/{pod_ref}")
        cid = pod.get("containerId")
        if not cid:
            click.echo(f"Pod {pod['podId']} has no container to copy from/to.", err=True)
            sys.exit(1)
        return f"{cid}:{cpath}", True

    r_src, src_is_pod = _resolve(src)
    r_dst, dst_is_pod = _resolve(dst)
    if src_is_pod == dst_is_pod:
        click.echo(
            "Error: exactly one of SRC or DST must be `<pod-id>:/container/path`.", err=True
        )
        sys.exit(2)
    res = subprocess.run(["docker", "cp", r_src, r_dst], check=False)
    sys.exit(res.returncode)


# ------------------------------------------------------------------
# Step 2: Templates, Volumes, Secrets, Registries
# ------------------------------------------------------------------


@main.group()
def templates() -> None:
    """Manage reusable pod templates."""


@templates.command("create")
@click.option("--name", required=True)
@click.option("--image", required=True)
@click.option("--description", default=None)
@click.option("--gpu-count", default=1, show_default=True, type=int)
@click.option("--gpu-shared", is_flag=True)
@click.option("--keep-alive/--no-keep-alive", default=True, show_default=True)
@click.option("--env", "env_pairs", multiple=True)
@click.option("--port", "ports", multiple=True)
@click.option("--secret", "secret_names", multiple=True)
@click.option("--registry", "registry_id", default=None)
@click.option("--ssh", "enable_ssh", is_flag=True)
@click.option("--jupyter", "enable_jupyter", is_flag=True)
@click.option("--auto-stop-minutes", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def templates_create(
    ctx: click.Context,
    name: str,
    image: str,
    description: str | None,
    gpu_count: int,
    gpu_shared: bool,
    keep_alive: bool,
    env_pairs: tuple[str, ...],
    ports: tuple[str, ...],
    secret_names: tuple[str, ...],
    registry_id: str | None,
    enable_ssh: bool,
    enable_jupyter: bool,
    auto_stop_minutes: int | None,
    as_json: bool,
) -> None:
    """Create a reusable pod template."""
    payload: dict[str, Any] = {
        "name": name,
        "image": image,
        "gpuCount": gpu_count,
        "gpuShared": gpu_shared,
        "keepAlive": keep_alive,
        "env": _parse_env_pairs(env_pairs),
        "ports": list(ports),
        "secretNames": list(secret_names),
        "enableSsh": enable_ssh,
        "enableJupyter": enable_jupyter,
    }
    if description:
        payload["description"] = description
    if registry_id:
        payload["registryId"] = registry_id
    if auto_stop_minutes is not None:
        payload["autoStopAfterMinutes"] = auto_stop_minutes
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/templates", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Created template {data['templateId']} ({data['name']}) image={data['image']}")


@templates.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def templates_list(ctx: click.Context, as_json: bool) -> None:
    """List pod templates."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/templates")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No templates.")
        return
    for t in data:
        click.echo(f"{t['templateId']}  {t['name']:<20}  gpus={t['gpuCount']}  image={t['image']}")


@templates.command("delete")
@click.argument("template_id")
@click.pass_context
def templates_delete(ctx: click.Context, template_id: str) -> None:
    """Delete a pod template."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "DELETE", f"/v1/templates/{template_id}")
    click.echo(f"Deleted template {data['templateId']} ({data['name']})")


@main.group()
def volumes() -> None:
    """Manage persistent shared volumes."""


@volumes.command("create")
@click.option("--name", required=True)
@click.option("--description", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def volumes_create(
    ctx: click.Context, name: str, description: str | None, as_json: bool
) -> None:
    """Create a named shared volume."""
    payload: dict[str, Any] = {"name": name}
    if description:
        payload["description"] = description
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/volumes", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Created volume {data['volumeId']} ({data['name']})")


@volumes.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def volumes_list(ctx: click.Context, as_json: bool) -> None:
    """List shared volumes."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/volumes")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No shared volumes.")
        return
    for v in data:
        click.echo(
            f"{v['volumeId']}  {v['name']:<20}  attached={len(v.get('attachedPodIds') or [])}"
        )


@volumes.command("delete")
@click.argument("volume_id")
@click.pass_context
def volumes_delete(ctx: click.Context, volume_id: str) -> None:
    """Delete a shared volume (refuses if attached to any pod)."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "DELETE", f"/v1/volumes/{volume_id}")
    click.echo(f"Deleted volume {data['volumeId']} ({data['name']})")


@main.group()
def secrets() -> None:
    """Manage encrypted secrets injected into pods."""


@secrets.command("set")
@click.argument("name")
@click.option("--value", default=None, help="Secret value; visible to other users, so prefer the prompt or --value-stdin")
@click.option("--value-stdin", is_flag=True, help="Read secret value from stdin")
@click.option("--description", default=None)
@click.pass_context
def secrets_set(
    ctx: click.Context,
    name: str,
    value: str | None,
    value_stdin: bool,
    description: str | None,
) -> None:
    """Create or update an encrypted secret."""
    if value_stdin:
        secret_val = sys.stdin.read().rstrip("\r\n")
    elif value is not None:
        _warn_visible_credential("--value")
        secret_val = value
    else:
        secret_val = click.prompt(f"Secret value for {name}", hide_input=True)
    payload: dict[str, Any] = {"name": name, "value": secret_val}
    if description:
        payload["description"] = description
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/secrets", json_body=payload)
    click.echo(f"Saved secret {data['name']}")


@secrets.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def secrets_list(ctx: click.Context, as_json: bool) -> None:
    """List secret names (values are never returned)."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/secrets")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No secrets.")
        return
    for s in data:
        desc = f"  {s['description']}" if s.get("description") else ""
        click.echo(f"{s['name']}{desc}")


@secrets.command("delete")
@click.argument("name")
@click.pass_context
def secrets_delete(ctx: click.Context, name: str) -> None:
    """Delete a secret."""
    client = _client_from_ctx(ctx)
    _handle_api_call(client.request_sync, "DELETE", f"/v1/secrets/{name}")
    click.echo(f"Deleted secret {name}")


@main.group()
def registries() -> None:
    """Manage private container registry credentials."""


@registries.command("add")
@click.option("--name", required=True)
@click.option("--server", required=True, help="Registry hostname e.g. ghcr.io, nvcr.io")
@click.option("--username", required=True)
@click.option("--password", default=None, help="Password/token; visible to other users, so prefer the prompt or --password-stdin")
@click.option("--password-stdin", is_flag=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def registries_add(
    ctx: click.Context,
    name: str,
    server: str,
    username: str,
    password: str | None,
    password_stdin: bool,
    as_json: bool,
) -> None:
    """Save private registry credentials (encrypted at rest)."""
    if password_stdin:
        pw = sys.stdin.read().rstrip("\r\n")
    elif password is not None:
        _warn_visible_credential("--password")
        pw = password
    else:
        pw = click.prompt(f"Password/token for {username}@{server}", hide_input=True)
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync,
        "POST",
        "/v1/registries",
        json_body={
            "name": name,
            "server": server,
            "username": username,
            "password": pw,
        },
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Saved registry {data['registryId']} ({data['name']}) -> {data['server']}")


@registries.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def registries_list(ctx: click.Context, as_json: bool) -> None:
    """List saved registries (passwords are never returned)."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/registries")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No registries.")
        return
    for r in data:
        click.echo(f"{r['registryId']}  {r['name']:<20}  {r['username']}@{r['server']}")


@registries.command("delete")
@click.argument("registry_id")
@click.pass_context
def registries_delete(ctx: click.Context, registry_id: str) -> None:
    """Delete a saved registry credential."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "DELETE", f"/v1/registries/{registry_id}")
    click.echo(f"Deleted registry {data['registryId']} ({data['name']})")


# ------------------------------------------------------------------
# Step 4: Serverless Endpoints & Jobs
# ------------------------------------------------------------------


@main.group()
def endpoints() -> None:
    """Manage local serverless GPU/CPU endpoints."""


@endpoints.command("create")
@click.option("--name", required=True)
@click.option("--image", default=None)
@click.option("--template", "template_id", default=None)
@click.option("--description", default=None)
@click.option("--mode", "worker_mode", type=click.Choice(["http", "sdk"]), default="sdk", show_default=True)
@click.option("--gpu-count", type=int, default=None)
@click.option("--gpu-shared", is_flag=True, default=None)
@click.option("--workdir", default=None)
@click.option("--env", "env_pairs", multiple=True)
@click.option("--secret", "secret_names", multiple=True, help="Attach stored secret (repeatable; replaces the template's)")
@click.option("--no-secrets", is_flag=True, help="Attach no secrets, not even inherited ones")
@click.option("--volume", "volumes", multiple=True, help="<vol>:<mount_path>[:ro|rw]")
@click.option("--registry", "registry_id", default=None)
@click.option("--http-port", type=int, default=8000, show_default=True)
@click.option("--http-health-path", default="/health", show_default=True)
@click.option("--http-invoke-path", default="/invoke", show_default=True)
@click.option("--http-envelope", type=click.Choice(["raw", "job"]), default="raw", show_default=True)
@click.option("--min-workers", type=int, default=0, show_default=True)
@click.option("--max-workers", type=int, default=1, show_default=True)
@click.option("--idle-timeout", type=int, default=120, show_default=True)
@click.option("--startup-timeout", type=int, default=600, show_default=True)
@click.option("--execution-timeout", type=int, default=600, show_default=True)
@click.option("--max-retries", type=int, default=0, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1)
@click.pass_context
def endpoints_create(
    ctx: click.Context,
    name: str,
    image: str | None,
    template_id: str | None,
    description: str | None,
    worker_mode: str,
    gpu_count: int | None,
    gpu_shared: bool | None,
    workdir: str | None,
    env_pairs: tuple[str, ...],
    secret_names: tuple[str, ...],
    no_secrets: bool,
    volumes: tuple[str, ...],
    registry_id: str | None,
    http_port: int,
    http_health_path: str,
    http_invoke_path: str,
    http_envelope: str,
    min_workers: int,
    max_workers: int,
    idle_timeout: int,
    startup_timeout: int,
    execution_timeout: int,
    max_retries: int,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Create a local serverless endpoint."""
    payload: dict[str, Any] = {
        "name": name,
        "workerMode": worker_mode,
        "httpPort": http_port,
        "httpHealthPath": http_health_path,
        "httpInvokePath": http_invoke_path,
        "httpEnvelope": http_envelope,
        "minWorkers": min_workers,
        "maxWorkers": max_workers,
        "idleTimeoutSeconds": idle_timeout,
        "startupTimeoutSeconds": startup_timeout,
        "executionTimeoutSeconds": execution_timeout,
        "maxRetries": max_retries,
    }
    if image is not None:
        payload["image"] = image
    if template_id is not None:
        payload["templateId"] = template_id
    if description is not None:
        payload["description"] = description
    if gpu_count is not None:
        payload["gpuCount"] = gpu_count
    if gpu_shared is not None:
        payload["gpuShared"] = gpu_shared
    if workdir is not None:
        payload["workdir"] = workdir
    if env_pairs:
        payload["env"] = _parse_env_pairs(env_pairs)
    _set_secret_names(payload, secret_names, no_secrets)
    if volumes:
        payload["volumes"] = _parse_volume_specs(volumes)
    if registry_id is not None:
        payload["registryId"] = registry_id
    if command:
        payload["command"] = list(command)

    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/endpoints", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        click.echo(
            f"Created endpoint {data['endpointId']} ({data['name']}) mode={data['workerMode']} "
            f"workers={data['minWorkers']}..{data['maxWorkers']}"
        )
        for w in data.get("warnings") or []:
            click.echo(f"Warning: {w}", err=True)


@endpoints.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def endpoints_list(ctx: click.Context, as_json: bool) -> None:
    """List serverless endpoints."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/endpoints")
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No endpoints.")
        return
    for ep in data:
        h = ep.get("health") or {}
        w_cnt = len(ep.get("workers") or [])
        click.echo(
            f"{ep['endpointId']}  {ep['name']:<20}  {ep['status']:<10}  mode={ep['workerMode']}  "
            f"workers={w_cnt}/{ep['maxWorkers']}  queued={h.get('jobsInQueue', 0)}  image={ep['image']}"
        )


@endpoints.command("get")
@click.argument("endpoint_id")
@click.pass_context
def endpoints_get(ctx: click.Context, endpoint_id: str) -> None:
    """Get details for a serverless endpoint."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", f"/v1/endpoints/{endpoint_id}")
    _print_json(data)


@endpoints.command("update")
@click.argument("endpoint_id")
@click.option("--image", default=None)
@click.option("--secret", "secret_names", multiple=True, help="Replace attached secrets (repeatable)")
@click.option("--no-secrets", is_flag=True, help="Detach all secrets")
@click.option("--min-workers", type=int, default=None)
@click.option("--max-workers", type=int, default=None)
@click.option("--idle-timeout", type=int, default=None)
@click.option("--reset-health", is_flag=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def endpoints_update(
    ctx: click.Context,
    endpoint_id: str,
    image: str | None,
    secret_names: tuple[str, ...],
    no_secrets: bool,
    min_workers: int | None,
    max_workers: int | None,
    idle_timeout: int | None,
    reset_health: bool,
    as_json: bool,
) -> None:
    """Update a serverless endpoint."""
    payload: dict[str, Any] = {"resetHealth": reset_health}
    if image is not None:
        payload["image"] = image
    _set_secret_names(payload, secret_names, no_secrets)
    if min_workers is not None:
        payload["minWorkers"] = min_workers
    if max_workers is not None:
        payload["maxWorkers"] = max_workers
    if idle_timeout is not None:
        payload["idleTimeoutSeconds"] = idle_timeout
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "PATCH", f"/v1/endpoints/{endpoint_id}", json_body=payload
    )
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Updated endpoint {data['endpointId']} (v{data['configVersion']}) status={data['status']}")


@endpoints.command("delete")
@click.argument("endpoint_id")
@click.pass_context
def endpoints_delete(ctx: click.Context, endpoint_id: str) -> None:
    """Delete a serverless endpoint and stop its workers."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "DELETE", f"/v1/endpoints/{endpoint_id}")
    click.echo(
        f"Deleted endpoint {data['endpointId']} ({data['name']}): "
        f"stopped_workers={data['stoppedWorkers']} purged_jobs={data['purgedQueuedJobs']}"
    )


@endpoints.command("purge")
@click.argument("endpoint_id")
@click.pass_context
def endpoints_purge(ctx: click.Context, endpoint_id: str) -> None:
    """Purge all IN_QUEUE jobs on an endpoint."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", f"/v1/endpoints/{endpoint_id}/purge-queue")
    click.echo(f"Purged {data['purgedJobCount']} queued job(s) on {data['endpointId']}")


@main.group()
def jobs() -> None:
    """Submit and manage serverless endpoint jobs."""


@jobs.command("run")
@click.argument("endpoint_id")
@click.option("--input", "input_json", default="{}", show_default=True, help="JSON input payload")
@click.option("--wait", "wait_seconds", type=int, default=None, help="Wait up to N seconds (max 45) for completion")
@click.option("--timeout", "exec_timeout", type=int, default=None)
@click.option("--request-key", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def jobs_run(
    ctx: click.Context,
    endpoint_id: str,
    input_json: str,
    wait_seconds: int | None,
    exec_timeout: int | None,
    request_key: str | None,
    as_json: bool,
) -> None:
    """Submit a job to a serverless endpoint."""
    try:
        parsed_input = json.loads(input_json)
    except ValueError as exc:
        click.echo(f"Invalid --input JSON: {exc}", err=True)
        sys.exit(2)
    payload: dict[str, Any] = {"input": parsed_input}
    if wait_seconds is not None:
        payload["waitSeconds"] = wait_seconds
    if exec_timeout is not None:
        payload["executionTimeoutSeconds"] = exec_timeout
    if request_key is not None:
        payload["requestKey"] = request_key
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/endpoints/{endpoint_id}/run", json_body=payload
    )
    if as_json or wait_seconds:
        _print_json(data)
    else:
        click.echo(f"Submitted job {data['jobId']} status={data['status']}")


@jobs.command("get")
@click.argument("endpoint_id")
@click.argument("job_id")
@click.option("--since-seq", type=int, default=None, help="Fetch stream chunks after sequence number")
@click.pass_context
def jobs_get(ctx: click.Context, endpoint_id: str, job_id: str, since_seq: int | None) -> None:
    """Inspect a serverless job."""
    params = {"sinceSeq": since_seq} if since_seq is not None else None
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "GET", f"/v1/endpoints/{endpoint_id}/jobs/{job_id}", params=params
    )
    _print_json(data)


@jobs.command("list")
@click.argument("endpoint_id")
@click.option("--status", default=None)
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def jobs_list(
    ctx: click.Context, endpoint_id: str, status: str | None, limit: int, as_json: bool
) -> None:
    """List jobs on a serverless endpoint."""
    params: dict[str, Any] = {"limit": limit}
    if status:
        params["status"] = status
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "GET", f"/v1/endpoints/{endpoint_id}/jobs", params=params
    )
    if as_json:
        _print_json(data)
        return
    if not data:
        click.echo("No jobs.")
        return
    for j in data:
        click.echo(f"{j['jobId']}  {j['status']:<12}  attempts={j['attempts']}  worker={j.get('workerId') or '-'}")


@jobs.command("cancel")
@click.argument("endpoint_id")
@click.argument("job_id")
@click.pass_context
def jobs_cancel(ctx: click.Context, endpoint_id: str, job_id: str) -> None:
    """Cancel a queued or running serverless job."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(
        client.request_sync, "POST", f"/v1/endpoints/{endpoint_id}/jobs/{job_id}/cancel"
    )
    click.echo(f"Job {data['jobId']} status={data['status']} ({data.get('note') or ''})")
