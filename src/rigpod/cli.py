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
        sys.exit(1)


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
    click.echo(f"Starting rigpod {__version__} on unix://{cfg.socket_path} (data={cfg.data_root})", err=True)
    run_server(cfg, log_level=log_level)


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


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Output raw JSON")
@click.pass_context
def capacity(ctx: click.Context, as_json: bool) -> None:
    """Show host CPU, RAM, GPU, and disk capacity."""
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "GET", "/v1/capacity")
    if as_json:
        _print_json(data)
        return
    click.echo(f"Host: {data['hostname']}  CPUs: {data['cpuCount']}  RAM: {data['memoryAvailableMb']}/{data['memoryTotalMb']} MB free")
    click.echo(
        f"Docker: {'ok ' + (data.get('dockerVersion') or '') if data['dockerAvailable'] else 'unavailable'}  "
        f"CDI: {'yes' if data['cdiAvailable'] else 'no'}  "
        f"Pods: {data['activePodCount']} active / {data['totalPodCount']} total"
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
        click.echo(f"GPUs ({data['freeGpuCount']}/{data['totalGpuCount']} free):")
        for g in gpus:
            alloc = f"allocated={g['allocatedPodId']}" if g.get("allocatedPodId") else "free"
            ext = f" ext_procs={len(g['externalProcesses'])}" if g.get("externalProcesses") else ""
            click.echo(
                f"  [{g['index']}] {g['name']} ({g['uuid']}) "
                f"{g['memoryUsedMb']}/{g['memoryTotalMb']} MB used, {alloc}{ext}"
            )


@main.group()
def pods() -> None:
    """Manage pods (create, list, get, start, stop, delete)."""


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
        click.echo(
            f"{p['podId']}  {p['name']:<20}  {p['status']:<12}  gpus={gpus}  image={p['image']}"
        )


@pods.command("create")
@click.option("--name", required=True)
@click.option("--image", required=True)
@click.option("--gpu-count", default=1, show_default=True, type=int)
@click.option("--gpu-id", "gpu_ids", multiple=True, help="Explicit GPU UUID (repeatable)")
@click.option("--keep-alive", is_flag=True, help="Keep pod alive if image default exits immediately")
@click.option("--env", "env_pairs", multiple=True, help="KEY=VALUE (repeatable)")
@click.option("--port", "ports", multiple=True, help="Port spec e.g. 8888/http (repeatable)")
@click.option("--shm-mb", type=int, default=None)
@click.option("--mem-mb", type=int, default=None)
@click.option("--cpus", type=float, default=None)
@click.option("--workdir", default="/workspace", show_default=True)
@click.option("--request-key", default=None)
@click.option("--json", "as_json", is_flag=True)
@click.argument("command", nargs=-1)
@click.pass_context
def pods_create(
    ctx: click.Context,
    name: str,
    image: str,
    gpu_count: int,
    gpu_ids: tuple[str, ...],
    keep_alive: bool,
    env_pairs: tuple[str, ...],
    ports: tuple[str, ...],
    shm_mb: int | None,
    mem_mb: int | None,
    cpus: float | None,
    workdir: str,
    request_key: str | None,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Create a new pod."""
    env: dict[str, str] = {}
    for item in env_pairs:
        if "=" not in item:
            click.echo(f"Invalid --env {item!r}; expected KEY=VALUE", err=True)
            sys.exit(2)
        k, v = item.split("=", 1)
        env[k] = v

    payload: dict[str, Any] = {
        "name": name,
        "image": image,
        "gpuCount": gpu_count,
        "keepAlive": keep_alive,
        "workdir": workdir,
        "env": env,
        "ports": list(ports),
    }
    if gpu_ids:
        payload["gpuIds"] = list(gpu_ids)
    if command:
        payload["command"] = list(command)
    if shm_mb is not None:
        payload["shmSizeMb"] = shm_mb
    if mem_mb is not None:
        payload["memoryLimitMb"] = mem_mb
    if cpus is not None:
        payload["cpuCount"] = cpus
    if request_key is not None:
        payload["requestKey"] = request_key

    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", "/v1/pods", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Created pod {data['podId']} ({data['name']}) status={data['status']}")
        for w in data.get("warnings") or []:
            click.echo(f"Warning: {w}", err=True)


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
@click.option("--recreate-if-missing", is_flag=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_start(
    ctx: click.Context,
    pod_id: str,
    gpu_ids: tuple[str, ...],
    recreate_if_missing: bool,
    as_json: bool,
) -> None:
    """Start a stopped pod."""
    payload: dict[str, Any] = {"recreateIfMissing": recreate_if_missing}
    if gpu_ids:
        payload["gpuIds"] = list(gpu_ids)
    client = _client_from_ctx(ctx)
    data = _handle_api_call(client.request_sync, "POST", f"/v1/pods/{pod_id}/start", json_body=payload)
    if as_json:
        _print_json(data)
    else:
        click.echo(f"Started pod {data['podId']} status={data['status']} gpuHealthy={data.get('gpuHealthy')}")


@pods.command("stop")
@click.argument("pod_id")
@click.option("--timeout", default=10, show_default=True, type=int)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def pods_stop(ctx: click.Context, pod_id: str, timeout: int, as_json: bool) -> None:
    """Stop a running pod (releases GPUs, keeps container disk & /workspace)."""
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
    """Delete a pod, its container, and its /workspace."""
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
    data = _handle_api_call(client.request_sync, "POST", f"/v1/pods/{pod_id}/exec", json_body=payload)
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
        click.echo(f"Started process {data['processId']} pid={data.get('pid')} status={data['status']}")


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
