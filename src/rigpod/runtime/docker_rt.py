"""Docker Engine runtime implementation for rigpod."""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import docker
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from docker.types import DeviceRequest, IPAMConfig, IPAMPool, LogConfig

from rigpod.config import DEFAULT_HELPER_IMAGE
from rigpod.errors import ConflictError, RigpodError, ServiceUnavailableError
from rigpod.models import PortMapping, PullProgress, parse_port_spec
from rigpod.runtime.base import (
    ContainerEvent,
    ContainerSpec,
    ContainerState,
    DetachedInspectResult,
    DetachedStartResult,
    DetachedStopResult,
    ExecResult,
    LogsResult,
    RuntimeInfo,
    WorkerContainerSpec,
)

logger = logging.getLogger(__name__)

MANAGED_LABEL = "rigpod.managed"
POD_ID_LABEL = "rigpod.pod_id"
WORKER_ID_LABEL = "rigpod.worker_id"
ENDPOINT_ID_LABEL = "rigpod.endpoint_id"
INSTANCE_ID_LABEL = "rigpod.instance_id"
KEEP_ALIVE_CMD = [
    "sh",
    "-c",
    "trap 'exit 0' TERM INT; while :; do sleep 60 & wait $!; done",
]

# Runs inside a fresh session (setsid) so $$ is PGID == PID.
# Uses `trap ':' TERM INT` (not `trap ''`) so SIGTERM is NOT ignored by exec'd children.
_DETACHED_WRAPPER_SCRIPT = r"""
job_dir="$1"
shift
shift
mkdir -p "$job_dir"
get_proc_start() {
  _s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  _r=${_s##*') '}
  set -- $_r
  shift 19 2>/dev/null || return 1
  _pstart=$1
}
_pstart=""
if get_proc_start "$$"; then
  printf '%s\n' "$_pstart" > "$job_dir/starttime"
fi
printf '%s\n' "$$" > "$job_dir/pid"
trap ':' TERM INT
"$@" > "$job_dir/output.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$job_dir/exit_code.tmp"
mv "$job_dir/exit_code.tmp" "$job_dir/exit_code"
exit "$rc"
"""

# Launcher ensures setsid is used (falling back to python3 os.setsid if setsid missing).
_SETSID_LAUNCHER = r"""
script="$1"
shift
if command -v setsid >/dev/null 2>&1; then
  exec setsid sh -c "$script" rigpod-job "$@"
elif command -v python3 >/dev/null 2>&1; then
  exec python3 -c 'import os, sys; os.setsid(); os.execvp("sh", ["sh", "-c", sys.argv[1], "rigpod-job", *sys.argv[2:]])' "$script" "$@"
else
  exec sh -c "$script" rigpod-job "$@"
fi
"""

_INSPECT_JOB_SCRIPT = r"""
job_dir="$1"
exp_pid="$2"
exp_start="$3"
tail_lines="$4"
max_bytes="$5"
pid=""
[ -r "$job_dir/pid" ] && pid=$(cat "$job_dir/pid" 2>/dev/null)
start=""
[ -r "$job_dir/starttime" ] && start=$(cat "$job_dir/starttime" 2>/dev/null)
ec=""
[ -r "$job_dir/exit_code" ] && ec=$(cat "$job_dir/exit_code" 2>/dev/null)
check_pid="${exp_pid:-$pid}"
check_start="${exp_start:-$start}"
alive=0
if [ -n "$check_pid" ] && [ -r "/proc/$check_pid/stat" ]; then
  _s=$(cat "/proc/$check_pid/stat" 2>/dev/null)
  if [ -n "$_s" ]; then
    _r=${_s##*') '}
    set -- $_r
    cur_state=$1
    shift 19 2>/dev/null && cur_start=$1 || cur_start=""
    if [ "$cur_state" != "Z" ]; then
      if [ -z "$check_start" ] || [ "$cur_start" = "$check_start" ]; then
        alive=1
      fi
    fi
  fi
fi
log_size=0
if [ -r "$job_dir/output.log" ]; then
  log_size=$(wc -c < "$job_dir/output.log" 2>/dev/null | tr -d ' ')
fi
printf 'PID=%s\nSTART=%s\nALIVE=%s\nEXIT=%s\nLOG_SIZE=%s\n---RIGPOD-LOG---\n' \
  "$pid" "$start" "$alive" "$ec" "$log_size"
if [ -r "$job_dir/output.log" ] && [ "$tail_lines" -gt 0 ] && [ "$max_bytes" -gt 0 ]; then
  tail -n "$tail_lines" "$job_dir/output.log" 2>/dev/null | tail -c "$max_bytes" 2>/dev/null || true
fi
"""

_SIGNAL_JOB_SCRIPT = r"""
pid="$1"
exp_start="$2"
sig="$3"
if [ -z "$pid" ] || [ ! -r "/proc/$pid/stat" ]; then
  echo "GONE"
  exit 0
fi
_s=$(cat "/proc/$pid/stat" 2>/dev/null)
if [ -z "$_s" ]; then
  echo "GONE"
  exit 0
fi
_r=${_s##*') '}
set -- $_r
cur_state=$1
shift 19 2>/dev/null && cur_start=$1 || cur_start=""
if [ "$cur_state" = "Z" ]; then
  echo "GONE"
  exit 0
fi
if [ -n "$exp_start" ] && [ "$cur_start" != "$exp_start" ]; then
  echo "MISMATCH"
  exit 0
fi
kill -s "$sig" -- "-$pid" 2>/dev/null || kill -s "$sig" "$pid" 2>/dev/null || true
echo "SIGNALLED"
"""

# The token arrives in the environment, not argv, because argv is visible to every user on the
# host. Config files in JUPYTER_CONFIG_PATH outrank the image's own, so an image that ships an
# empty token cannot turn authentication off.
_JUPYTER_SCRIPT = r"""
umask 077
rm -rf /tmp/.rigpod-jupyter.*
cfg=$(mktemp -d /tmp/.rigpod-jupyter.XXXXXX) || exit 1
for name in jupyter_server_config jupyter_lab_config jupyter_notebook_config; do
  printf '{"ServerApp":{"token":"%s"},"IdentityProvider":{"token":"%s"},"NotebookApp":{"token":"%s"}}\n' \
    "$JUPYTER_TOKEN" "$JUPYTER_TOKEN" "$JUPYTER_TOKEN" > "$cfg/$name.json" || exit 1
done
JUPYTER_CONFIG_PATH="$cfg${JUPYTER_CONFIG_PATH:+:$JUPYTER_CONFIG_PATH}"
export JUPYTER_CONFIG_PATH
exec jupyter "$1" --ip=0.0.0.0 --port=8888 --no-browser --allow-root "--ServerApp.root_dir=$2"
"""


def is_selinux_enforcing() -> bool:
    enforce = Path("/sys/fs/selinux/enforce")
    try:
        return enforce.exists() and enforce.read_text(encoding="utf-8").strip() == "1"
    except OSError:
        return False


def _parse_docker_ports(
    container_attrs: dict[str, Any],
    ports_spec: list[str] | None = None,
    ssh_host: str | None = None,
) -> list[PortMapping]:
    spec_types: dict[tuple[int, str], str] = {}
    for spec in ports_spec or []:
        try:
            pnum, proto, stype = parse_port_spec(spec)
            spec_types[(pnum, proto)] = stype
        except ValueError:
            pass

    net_ports = (container_attrs.get("NetworkSettings") or {}).get("Ports") or {}
    mappings: list[PortMapping] = []
    for key, bindings in net_ports.items():
        if "/" not in key:
            continue
        p_str, proto = key.split("/", 1)
        try:
            cport = int(p_str)
        except ValueError:
            continue
        stype = spec_types.get((cport, proto), proto)
        if not bindings:
            mappings.append(PortMapping(containerPort=cport, protocol=proto, serviceType=stype))
            continue
        b = bindings[0]
        host_ip = b.get("HostIp") or "127.0.0.1"
        host_port = int(b["HostPort"]) if b.get("HostPort") else None
        host_url: str | None = None
        tunnel_cmd: str | None = None
        if host_port is not None:
            display_ip = "127.0.0.1" if host_ip in ("0.0.0.0", "::", "") else host_ip
            if stype in ("http", "https"):
                host_url = f"{stype}://{display_ip}:{host_port}"
            else:
                host_url = f"{display_ip}:{host_port}"
            ssh_target = ssh_host or "<gpu-host>"
            if host_ip in ("127.0.0.1", "localhost", "::1"):
                tunnel_cmd = f"ssh -N -L {host_port}:127.0.0.1:{host_port} {ssh_target}"
        mappings.append(
            PortMapping(
                containerPort=cport,
                protocol=proto,
                serviceType=stype,
                hostIp=host_ip,
                hostPort=host_port,
                hostUrl=host_url,
                sshTunnelCommand=tunnel_cmd,
            )
        )
    return mappings


def _container_to_state(
    container: Any,
    *,
    ports_spec: list[str] | None = None,
    ssh_host: str | None = None,
    network_name: str | None = None,
) -> ContainerState:
    attrs = container.attrs or {}
    state = attrs.get("State") or {}
    labels = (attrs.get("Config") or {}).get("Labels") or {}
    status = str(state.get("Status") or "unknown").lower()
    running = bool(state.get("Running", False))
    exit_code = state.get("ExitCode")
    if running:
        exit_code = None
    started_at = state.get("StartedAt")
    if started_at and str(started_at).startswith("0001-01-01"):
        started_at = None
    finished_at = state.get("FinishedAt")
    if finished_at and str(finished_at).startswith("0001-01-01"):
        finished_at = None
    name = (attrs.get("Name") or container.name or "").lstrip("/")

    container_ip: str | None = None
    networks = (attrs.get("NetworkSettings") or {}).get("Networks") or {}
    if network_name and network_name in networks:
        container_ip = networks[network_name].get("IPAddress") or None
    elif networks:
        for net_info in networks.values():
            if net_info.get("IPAddress"):
                container_ip = net_info["IPAddress"]
                break

    return ContainerState(
        container_id=container.id,
        container_name=name,
        pod_id=labels.get(POD_ID_LABEL),
        worker_id=labels.get(WORKER_ID_LABEL),
        endpoint_id=labels.get(ENDPOINT_ID_LABEL),
        instance_id=labels.get(INSTANCE_ID_LABEL),
        container_ip=container_ip,
        status=status,
        running=running,
        exit_code=int(exit_code) if exit_code is not None else None,
        started_at=started_at,
        finished_at=finished_at,
        oom_killed=bool(state.get("OOMKilled", False)),
        error=state.get("Error") or None,
        ports=_parse_docker_ports(attrs, ports_spec=ports_spec, ssh_host=ssh_host),
    )


class DockerRuntime:
    """Real Docker Engine runtime backed by docker-py."""

    def __init__(
        self,
        *,
        helper_image: str = DEFAULT_HELPER_IMAGE,
        ssh_host: str | None = None,
        inject_docker_proxy: bool = False,
    ) -> None:
        self._helper_image = helper_image
        self._inject_docker_proxy = inject_docker_proxy
        self._ssh_host = ssh_host
        self._client: docker.DockerClient | None = None
        self._lock = threading.Lock()

    def _get_client(self) -> docker.DockerClient:
        with self._lock:
            if self._client is None:
                try:
                    self._client = docker.from_env()
                except DockerException as exc:
                    raise ServiceUnavailableError(
                        f"Cannot connect to Docker daemon: {exc}"
                    ) from exc
            return self._client

    def info(self) -> RuntimeInfo:
        selinux = is_selinux_enforcing()
        try:
            client = self._get_client()
            info_dict = client.info()
            ver_dict = client.version()
            return RuntimeInfo(
                docker_available=True,
                docker_version=str(ver_dict.get("Version") or info_dict.get("ServerVersion") or ""),
                docker_root_dir=info_dict.get("DockerRootDir"),
                selinux_enforcing=selinux,
            )
        except Exception:
            return RuntimeInfo(docker_available=False, selinux_enforcing=selinux)

    def image_exists(self, image: str) -> bool:
        client = self._get_client()
        try:
            client.images.get(image)
            return True
        except ImageNotFound:
            return False

    def pull_image(
        self,
        image: str,
        on_progress: Callable[[PullProgress], None] | None = None,
        auth_config: dict[str, str] | None = None,
    ) -> None:
        client = self._get_client()
        layer_totals: dict[str, int] = {}
        layer_currents: dict[str, int] = {}
        layer_done: set[str] = set()
        last_emit = 0.0

        def emit(status: str, message: str | None = None, force: bool = False) -> None:
            nonlocal last_emit
            if on_progress is None:
                return
            now = time.monotonic()
            if not force and (now - last_emit) < 0.5:
                return
            last_emit = now
            total = sum(layer_totals.values())
            completed = sum(layer_currents.values())
            pct = round((completed / total) * 100.0, 1) if total > 0 else None
            on_progress(
                PullProgress(
                    status=status,
                    message=message,
                    completedBytes=completed,
                    totalBytes=total,
                    percent=pct,
                    layersDone=len(layer_done),
                    layersTotal=max(len(layer_totals), len(layer_done)),
                )
            )

        emit("pulling", f"Pulling {image}", force=True)
        try:
            pull_kwargs: dict[str, Any] = {"stream": True, "decode": True}
            if auth_config:
                pull_kwargs["auth_config"] = auth_config
            stream = client.api.pull(image, **pull_kwargs)
            for chunk in stream:
                if "error" in chunk:
                    raise RigpodError(
                        f"Failed to pull image {image!r}: {chunk['error']}",
                        status_code=400,
                        code="image_pull_failed",
                    )
                lid = chunk.get("id")
                status = str(chunk.get("status") or "")
                detail = chunk.get("progressDetail") or {}
                if lid:
                    # Track download + extract phases separately so progress doesn't jump backwards
                    phase_key = f"{lid}:{status}" if status in ("Downloading", "Extracting") else None
                    if phase_key:
                        if "total" in detail and detail["total"]:
                            layer_totals[phase_key] = int(detail["total"])
                        if "current" in detail and detail["current"] is not None:
                            layer_currents[phase_key] = int(detail["current"])
                    if status in ("Download complete",):
                        dl_key = f"{lid}:Downloading"
                        if dl_key in layer_totals:
                            layer_currents[dl_key] = layer_totals[dl_key]
                    if status in ("Pull complete", "Already exists"):
                        layer_done.add(lid)
                        for pfx in ("Downloading", "Extracting"):
                            k = f"{lid}:{pfx}"
                            if k in layer_totals:
                                layer_currents[k] = layer_totals[k]
                emit("pulling", status or f"Pulling {image}")
            emit("complete", f"Pulled {image}", force=True)
        except RigpodError:
            raise
        except APIError as exc:
            raise RigpodError(
                f"Docker error pulling image {image!r}: {exc.explanation or exc}",
                status_code=400,
                code="image_pull_failed",
            ) from exc

    def create_and_start_container(self, spec: ContainerSpec) -> ContainerState:
        client = self._get_client()

        # Prepare workspace directory on host
        ws_path = Path(spec.workspace_host_path)
        ws_path.mkdir(parents=True, exist_ok=True)
        # Workspace lives inside 0700 parent, so 0777 lets non-root container users write to /workspace
        os.chmod(ws_path, 0o777)

        # Environment: enforce NVIDIA_VISIBLE_DEVICES=void for CPU pods
        env = dict(spec.env)
        if not spec.gpu_uuids:
            env["NVIDIA_VISIBLE_DEVICES"] = "void"

        # Mounts: pod workspace (:Z private) + rigpod shared volumes (:z shared) + owner extra_mounts
        selinux = is_selinux_enforcing()
        ws_mode = "rw,Z" if selinux else "rw"
        volumes: dict[str, dict[str, str]] = {
            str(ws_path): {"bind": "/workspace", "mode": ws_mode}
        }
        for svol in spec.shared_volumes:
            sv_path = Path(svol.host_path)
            sv_path.mkdir(parents=True, exist_ok=True)
            os.chmod(sv_path, 0o777)
            base_mode = "ro" if svol.read_only else "rw"
            sv_mode = f"{base_mode},z" if selinux else base_mode
            volumes[str(sv_path)] = {"bind": svol.container_path, "mode": sv_mode}
        for extra in spec.extra_mounts:
            volumes[extra.host_path] = {
                "bind": extra.container_path,
                "mode": "ro" if extra.read_only else "rw",
            }

        # Ports: bind to port_bind_address (default 127.0.0.1) with ephemeral host port
        ports_cfg: dict[str, tuple[str, None]] = {}
        for pspec in spec.ports_spec:
            cport, proto, _ = parse_port_spec(pspec)
            ports_cfg[f"{cport}/{proto}"] = (spec.port_bind_address, None)

        # GPU attachment: prefer CDI (nvidia.com/gpu=<UUID>) where available, else DeviceRequest
        device_requests: list[DeviceRequest] = []
        if spec.gpu_uuids:
            if spec.use_cdi:
                device_requests.append(
                    DeviceRequest(
                        driver="cdi",
                        device_ids=[f"nvidia.com/gpu={u}" for u in spec.gpu_uuids],
                    )
                )
            else:
                device_requests.append(
                    DeviceRequest(
                        driver="nvidia",
                        device_ids=list(spec.gpu_uuids),
                        capabilities=[["gpu"]],
                    )
                )

        # Command: explicit argv or keep-alive if requested
        cmd = spec.command
        if cmd is None and spec.keep_alive:
            cmd = KEEP_ALIVE_CMD

        # Security hardening & resource limits
        security_opt = ["no-new-privileges:true"] if spec.no_new_privileges else None
        nano_cpus = int(spec.cpu_count * 1_000_000_000) if spec.cpu_count else None
        mem_limit = f"{spec.memory_limit_mb}m" if spec.memory_limit_mb else None

        create_kwargs: dict[str, Any] = {
            "image": spec.image,
            "name": spec.container_name,
            "command": cmd,
            "working_dir": spec.workdir,
            "environment": env,
            "use_config_proxy": self._inject_docker_proxy,
            "volumes": volumes,
            "ports": ports_cfg or None,
            "shm_size": f"{spec.shm_size_mb}m",
            "mem_limit": mem_limit,
            "nano_cpus": nano_cpus,
            "pids_limit": spec.pids_limit,
            "init": True,
            "privileged": False,
            "restart_policy": {"Name": "no"},
            "log_config": LogConfig(
                type="json-file",
                config={
                    "max-size": spec.log_max_size,
                    "max-file": spec.log_max_file,
                },
            ),
            "labels": {
                MANAGED_LABEL: "true",
                POD_ID_LABEL: spec.pod_id,
                **({INSTANCE_ID_LABEL: spec.instance_id} if spec.instance_id else {}),
            },
            "detach": True,
        }
        if device_requests:
            create_kwargs["device_requests"] = device_requests
        if security_opt:
            create_kwargs["security_opt"] = security_opt

        container = None
        try:
            container = client.containers.create(**create_kwargs)
            container.start()
            container.reload()
            return _container_to_state(
                container, ports_spec=spec.ports_spec, ssh_host=self._ssh_host
            )
        except APIError as exc:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            raise RigpodError(
                f"Docker failed to start container for pod {spec.pod_id}: {exc.explanation or exc}",
                status_code=500,
                code="container_start_failed",
            ) from exc

    def ensure_serverless_network(
        self,
        *,
        network_name: str,
        bridge_name: str,
        subnet: str,
        gateway: str,
    ) -> tuple[str, bool]:
        """Create or validate the rigpod-managed Docker bridge network.

        Returns (gateway_ip, recreated_bool).
        """
        client = self._get_client()
        try:
            net = client.networks.get(network_name)
            net.reload()
            attrs = net.attrs or {}
            labels = attrs.get("Labels") or {}
            opts = attrs.get("Options") or {}
            ipam_cfgs = (attrs.get("IPAM") or {}).get("Config") or []
            pool = ipam_cfgs[0] if len(ipam_cfgs) == 1 else {}
            managed = labels.get(MANAGED_LABEL) == "true"
            checks = {
                "managed by rigpod": managed,
                "driver bridge": attrs.get("Driver") == "bridge",
                f"gateway {gateway}": pool.get("Gateway") == gateway,
                f"subnet {subnet}": pool.get("Subnet") == subnet,
                f"interface {bridge_name}": opts.get("com.docker.network.bridge.name")
                == bridge_name,
                "container-to-container traffic disabled": opts.get(
                    "com.docker.network.bridge.enable_icc"
                )
                == "false",
            }
            unmet = [name for name, ok in checks.items() if not ok]
            if not unmet:
                return gateway, False
            # Recreate our own network when nothing uses it. Never run workers on any other
            # mismatch: they would lose the isolation that the callback server relies on.
            if managed and not (attrs.get("Containers") or {}):
                net.remove()
            else:
                raise ConflictError(
                    f"Docker network {network_name!r} exists but is not: {', '.join(unmet)}. "
                    f"Remove it with `docker network rm {network_name}`, or set a different "
                    "`serverless_network_name` in config.toml.",
                    details={"unmetNetworkRequirements": unmet},
                )
        except NotFound:
            pass

        ipam_pool = IPAMPool(subnet=subnet, gateway=gateway)
        ipam_cfg = IPAMConfig(pool_configs=[ipam_pool])
        try:
            net = client.networks.create(
                name=network_name,
                driver="bridge",
                ipam=ipam_cfg,
                options={
                    "com.docker.network.bridge.name": bridge_name,
                    "com.docker.network.bridge.enable_icc": "false",
                },
                labels={MANAGED_LABEL: "true"},
            )
            net.reload()
            ipam_cfgs = ((net.attrs or {}).get("IPAM") or {}).get("Config") or []
            return str(ipam_cfgs[0].get("Gateway") if ipam_cfgs else gateway), True
        except APIError as exc:
            raise RigpodError(
                f"Failed to create serverless Docker bridge network {network_name!r} "
                f"({bridge_name}, {subnet}): {exc.explanation or exc}",
                status_code=500,
                code="network_setup_failed",
            ) from exc

    def create_and_start_worker_container(
        self, spec: WorkerContainerSpec
    ) -> ContainerState:
        """Start an unmodified serverless worker container (preserves image CMD/ENTRYPOINT/WORKDIR)."""
        client = self._get_client()

        env = dict(spec.env)
        if not spec.gpu_uuids:
            env["NVIDIA_VISIBLE_DEVICES"] = "void"

        selinux = is_selinux_enforcing()
        volumes: dict[str, dict[str, str]] = {}
        for svol in spec.shared_volumes:
            sv_path = Path(svol.host_path)
            sv_path.mkdir(parents=True, exist_ok=True)
            os.chmod(sv_path, 0o777)
            base_mode = "ro" if svol.read_only else "rw"
            sv_mode = f"{base_mode},z" if selinux else base_mode
            volumes[str(sv_path)] = {"bind": svol.container_path, "mode": sv_mode}

        device_requests: list[DeviceRequest] = []
        if spec.gpu_uuids:
            if spec.use_cdi:
                device_requests.append(
                    DeviceRequest(
                        driver="cdi",
                        device_ids=[f"nvidia.com/gpu={u}" for u in spec.gpu_uuids],
                    )
                )
            else:
                device_requests.append(
                    DeviceRequest(
                        driver="nvidia",
                        device_ids=list(spec.gpu_uuids),
                        capabilities=[["gpu"]],
                    )
                )

        security_opt = ["no-new-privileges:true"] if spec.no_new_privileges else None
        nano_cpus = int(spec.cpu_count * 1_000_000_000) if spec.cpu_count else None
        mem_limit = f"{spec.memory_limit_mb}m" if spec.memory_limit_mb else None

        create_kwargs: dict[str, Any] = {
            "image": spec.image,
            "name": spec.container_name,
            "environment": env,
            "use_config_proxy": self._inject_docker_proxy,
            "volumes": volumes or None,
            "network": spec.network_name,
            "shm_size": f"{spec.shm_size_mb}m",
            "mem_limit": mem_limit,
            "nano_cpus": nano_cpus,
            "pids_limit": spec.pids_limit,
            "init": True,
            "privileged": False,
            "restart_policy": {"Name": "no"},
            "log_config": LogConfig(
                type="json-file",
                config={
                    "max-size": spec.log_max_size,
                    "max-file": spec.log_max_file,
                },
            ),
            "labels": {
                MANAGED_LABEL: "true",
                WORKER_ID_LABEL: spec.worker_id,
                ENDPOINT_ID_LABEL: spec.endpoint_id,
                **({INSTANCE_ID_LABEL: spec.instance_id} if spec.instance_id else {}),
            },
            "detach": True,
        }
        # Only override CMD or WORKDIR if explicitly specified on the endpoint!
        if spec.command is not None:
            create_kwargs["command"] = spec.command
        if spec.workdir is not None:
            create_kwargs["working_dir"] = spec.workdir
        if device_requests:
            create_kwargs["device_requests"] = device_requests
        if security_opt:
            create_kwargs["security_opt"] = security_opt

        container = None
        try:
            container = client.containers.create(**create_kwargs)
            container.start()
            container.reload()
            return _container_to_state(
                container, ssh_host=self._ssh_host, network_name=spec.network_name
            )
        except APIError as exc:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            raise RigpodError(
                f"Docker failed to start worker container {spec.worker_id}: {exc.explanation or exc}",
                status_code=500,
                code="worker_start_failed",
            ) from exc

    def check_bridge_reachability(
        self,
        *,
        network_name: str,
        gateway_ip: str,
        port: int,
    ) -> tuple[bool, str]:
        """Verify a container on `network_name` can reach the host callback server on gateway_ip:port."""
        img = self._ensure_helper_image()
        if not img:
            return False, f"Helper image {self._helper_image} is missing and could not be pulled"
        client = self._get_client()
        probe_script = (
            f"if command -v python3 >/dev/null 2>&1; then "
            f"python3 -c \"import urllib.request; print(urllib.request.urlopen('http://{gateway_ip}:{port}/worker/health', timeout=4).read().decode())\"; "
            f"elif command -v wget >/dev/null 2>&1; then "
            f"wget -qO- -T 4 http://{gateway_ip}:{port}/worker/health; "
            f"elif command -v curl >/dev/null 2>&1; then "
            f"curl -fsS --max-time 4 http://{gateway_ip}:{port}/worker/health; "
            f"else echo NO_HTTP_CLIENT; exit 1; fi"
        )
        try:
            out = client.containers.run(
                img,
                entrypoint=["sh", "-c"],
                command=[probe_script],
                network=network_name,
                use_config_proxy=False,
                privileged=False,
                remove=True,
                stderr=True,
            )
            txt = out.decode("utf-8", errors="replace").strip()
            if "ok" in txt.lower():
                return True, f"Bridge reachable at http://{gateway_ip}:{port}"
            return False, f"Unexpected probe response: {txt}"
        except Exception as exc:
            return (
                False,
                f"Worker containers on {network_name} cannot reach http://{gateway_ip}:{port} ({exc}). "
                f"Check host firewall rules on the rigpod bridge interface.",
            )

    def start_container(self, container_id: str) -> ContainerState:
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
            container.start()
            container.reload()
            return _container_to_state(container, ssh_host=self._ssh_host)
        except NotFound as exc:
            raise ConflictError(
                f"Container {container_id!r} no longer exists in Docker",
                details={"containerMissing": True},
            ) from exc
        except APIError as exc:
            raise RigpodError(
                f"Failed to start container {container_id!r}: {exc.explanation or exc}",
                status_code=500,
                code="container_start_failed",
            ) from exc

    def stop_container(self, container_id: str, timeout: int = 10) -> ContainerState:
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
            container.stop(timeout=timeout)
            container.reload()
            return _container_to_state(container, ssh_host=self._ssh_host)
        except NotFound:
            return ContainerState(
                container_id=container_id,
                container_name="",
                pod_id=None,
                status="removed",
                running=False,
            )
        except APIError as exc:
            raise RigpodError(
                f"Failed to stop container {container_id!r}: {exc.explanation or exc}",
                status_code=500,
                code="container_stop_failed",
            ) from exc

    def remove_container(self, container_id: str, force: bool = True) -> bool:
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
            container.remove(force=force)
            return True
        except NotFound:
            return False
        except APIError as exc:
            raise RigpodError(
                f"Failed to remove container {container_id!r}: {exc.explanation or exc}",
                status_code=500,
                code="container_remove_failed",
            ) from exc

    def inspect_container(self, container_id: str) -> ContainerState | None:
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
            return _container_to_state(container, ssh_host=self._ssh_host)
        except NotFound:
            return None

    def list_managed_containers(self) -> list[ContainerState]:
        client = self._get_client()
        containers = client.containers.list(
            all=True, filters={"label": f"{MANAGED_LABEL}=true"}
        )
        return [_container_to_state(c, ssh_host=self._ssh_host) for c in containers]

    def probe_gpu(
        self,
        container_id: str,
        expected_uuids: list[str],
        timeout: int = 15,
    ) -> tuple[bool, str]:
        if not expected_uuids:
            return True, "CPU pod (no GPU assigned)"
        probe_script = (
            "if command -v nvidia-smi >/dev/null 2>&1; then "
            "nvidia-smi --query-gpu=uuid --format=csv,noheader; "
            "elif [ -c /dev/nvidia0 ]; then "
            "echo DEVICE_OK; "
            "else "
            "echo NO_GPU_DEVICE; exit 1; "
            "fi"
        )
        res = self.exec_command(
            container_id,
            ["sh", "-c", probe_script],
            workdir="/",
            env={},
            timeout_seconds=min(timeout, 15),
            max_output_bytes=4096,
        )
        if res.timed_out:
            return False, "GPU health probe timed out"
        if res.exit_code != 0:
            return False, f"GPU probe failed (exit {res.exit_code}): {res.output.strip()}"
        out = res.output.strip()
        if out == "DEVICE_OK":
            return True, "GPU device node /dev/nvidia0 verified (nvidia-smi not in image)"
        seen = {line.strip() for line in out.splitlines() if line.strip()}
        missing = [u for u in expected_uuids if u not in seen]
        if missing:
            return False, f"Expected GPU UUID(s) not visible inside pod: {missing}; saw: {sorted(seen)}"
        return True, f"Verified {len(expected_uuids)} GPU(s) via nvidia-smi"

    def _raw_exec(
        self,
        container_id: str,
        cmd: list[str],
        *,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
        detach: bool = False,
    ) -> tuple[int | None, bytes]:
        client = self._get_client()
        exec_id = client.api.exec_create(
            container_id,
            cmd,
            stdout=not detach,
            stderr=not detach,
            workdir=workdir,
            environment=env or None,
        )["Id"]
        if detach:
            client.api.exec_start(exec_id, detach=True)
            return None, b""
        out = client.api.exec_start(exec_id, detach=False)
        info = client.api.exec_inspect(exec_id)
        return info.get("ExitCode"), (out or b"")

    def exec_command(
        self,
        container_id: str,
        command: list[str],
        *,
        workdir: str,
        env: dict[str, str],
        timeout_seconds: int,
        max_output_bytes: int = 65536,
    ) -> ExecResult:
        """Run a short command in its own process group; kill the whole group on timeout."""
        t0 = time.monotonic()
        exec_id = uuid.uuid4().hex[:12]
        job_dir = f"/tmp/.rigpod-exec/{exec_id}"

        started = self.start_detached_process(
            container_id,
            job_id=exec_id,
            job_dir=job_dir,
            command=command,
            workdir=workdir,
            env=env,
        )
        deadline = t0 + timeout_seconds
        timed_out = False
        inspected: DetachedInspectResult | None = None

        try:
            poll_interval = 0.05
            while True:
                inspected = self.inspect_detached_process(
                    container_id,
                    job_dir=job_dir,
                    expected_pid=started.pid,
                    expected_starttime=started.proc_starttime,
                    tail_lines=10000,
                    max_bytes=max_output_bytes,
                )
                if inspected.exit_code is not None or (
                    not inspected.alive and (started.pid is not None or time.monotonic() - t0 > 0.5)
                ):
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    if inspected.pid or started.pid:
                        self.stop_detached_process(
                            container_id,
                            job_dir=job_dir,
                            expected_pid=started.pid or inspected.pid,
                            expected_starttime=started.proc_starttime or inspected.proc_starttime,
                            grace_seconds=2,
                        )
                    # Capture final output after termination
                    inspected = self.inspect_detached_process(
                        container_id,
                        job_dir=job_dir,
                        expected_pid=started.pid,
                        expected_starttime=started.proc_starttime,
                        tail_lines=10000,
                        max_bytes=max_output_bytes,
                    )
                    break
                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 1.5, 0.25)
        finally:
            try:
                self._raw_exec(container_id, ["rm", "-rf", job_dir])
            except Exception:
                pass

        duration_ms = int((time.monotonic() - t0) * 1000)
        return ExecResult(
            exit_code=None if timed_out else (inspected.exit_code if inspected else None),
            output=inspected.output_tail if inspected else "",
            truncated=inspected.output_truncated if inspected else False,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    def start_detached_process(
        self,
        container_id: str,
        *,
        job_id: str,
        job_dir: str,
        command: list[str],
        workdir: str,
        env: dict[str, str],
    ) -> DetachedStartResult:
        launcher_cmd = [
            "sh",
            "-c",
            _SETSID_LAUNCHER,
            "rigpod-launch",
            _DETACHED_WRAPPER_SCRIPT,
            job_dir,
            "--",
            *command,
        ]
        self._raw_exec(
            container_id,
            launcher_cmd,
            workdir=workdir,
            env=env,
            detach=True,
        )

        # Wait briefly for wrapper to write pid & starttime (usually <20ms)
        pid: int | None = None
        proc_start: str | None = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = self.inspect_detached_process(
                container_id,
                job_dir=job_dir,
                expected_pid=None,
                expected_starttime=None,
                tail_lines=0,
                max_bytes=0,
            )
            if res.pid is not None:
                pid = res.pid
                proc_start = res.proc_starttime
                break
            if res.exit_code is not None:
                break
            time.sleep(0.03)

        return DetachedStartResult(pid=pid, proc_starttime=proc_start)

    def inspect_detached_process(
        self,
        container_id: str,
        *,
        job_dir: str,
        expected_pid: int | None,
        expected_starttime: str | None,
        tail_lines: int = 100,
        max_bytes: int = 32768,
    ) -> DetachedInspectResult:
        cmd = [
            "sh",
            "-c",
            _INSPECT_JOB_SCRIPT,
            "rigpod-inspect",
            job_dir,
            str(expected_pid) if expected_pid is not None else "",
            expected_starttime or "",
            str(max(0, tail_lines)),
            str(max(0, max_bytes)),
        ]
        _, raw_bytes = self._raw_exec(container_id, cmd)
        marker = b"---RIGPOD-LOG---\n"
        if marker in raw_bytes:
            header_b, log_b = raw_bytes.split(marker, 1)
        else:
            header_b, log_b = raw_bytes, b""

        meta: dict[str, str] = {}
        for line in header_b.decode("utf-8", errors="replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()

        pid_s = meta.get("PID", "")
        pid = int(pid_s) if pid_s.isdigit() else None
        start = meta.get("START") or None
        alive = meta.get("ALIVE") == "1"
        exit_s = meta.get("EXIT", "")
        exit_code: int | None = None
        if exit_s:
            try:
                exit_code = int(exit_s)
            except ValueError:
                exit_code = None
        log_size_s = meta.get("LOG_SIZE", "0")
        log_size = int(log_size_s) if log_size_s.isdigit() else len(log_b)
        output_text = log_b.decode("utf-8", errors="replace")
        truncated = log_size > len(log_b) if max_bytes > 0 and tail_lines > 0 else False
        return DetachedInspectResult(
            pid=pid,
            proc_starttime=start,
            alive=alive,
            exit_code=exit_code,
            output_tail=output_text,
            output_truncated=truncated,
        )

    def stop_detached_process(
        self,
        container_id: str,
        *,
        job_dir: str,
        expected_pid: int | None,
        expected_starttime: str | None,
        grace_seconds: int = 5,
    ) -> DetachedStopResult:
        inspected = self.inspect_detached_process(
            container_id,
            job_dir=job_dir,
            expected_pid=expected_pid,
            expected_starttime=expected_starttime,
            tail_lines=0,
            max_bytes=0,
        )
        pid = expected_pid or inspected.pid
        start = expected_starttime or inspected.proc_starttime

        if not inspected.alive or pid is None:
            return DetachedStopResult(
                signal_sent="ALREADY_EXITED",
                stopped=True,
                exit_code=inspected.exit_code,
            )

        def send_sig(sig: str) -> str:
            _, out = self._raw_exec(
                container_id,
                [
                    "sh",
                    "-c",
                    _SIGNAL_JOB_SCRIPT,
                    "rigpod-signal",
                    str(pid),
                    start or "",
                    sig,
                ],
            )
            return out.decode("utf-8", errors="replace").strip()

        res = send_sig("TERM")
        if res == "GONE":
            after = self.inspect_detached_process(
                container_id,
                job_dir=job_dir,
                expected_pid=pid,
                expected_starttime=start,
                tail_lines=0,
                max_bytes=0,
            )
            return DetachedStopResult(
                signal_sent="ALREADY_EXITED", stopped=True, exit_code=after.exit_code
            )
        if res == "MISMATCH":
            return DetachedStopResult(signal_sent="PID_MISMATCH", stopped=True)

        # Wait up to grace_seconds for process group to exit cleanly
        deadline = time.monotonic() + max(0, grace_seconds)
        while time.monotonic() < deadline:
            time.sleep(0.15)
            cur = self.inspect_detached_process(
                container_id,
                job_dir=job_dir,
                expected_pid=pid,
                expected_starttime=start,
                tail_lines=0,
                max_bytes=0,
            )
            if not cur.alive:
                return DetachedStopResult(
                    signal_sent="TERM", stopped=True, exit_code=cur.exit_code
                )

        # Still alive after grace period -> send KILL to entire process group
        res_kill = send_sig("KILL")
        if res_kill == "MISMATCH":
            return DetachedStopResult(signal_sent="PID_MISMATCH", stopped=True)

        # Wait briefly for kernel cleanup
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            time.sleep(0.1)
            cur = self.inspect_detached_process(
                container_id,
                job_dir=job_dir,
                expected_pid=pid,
                expected_starttime=start,
                tail_lines=0,
                max_bytes=0,
            )
            if not cur.alive:
                return DetachedStopResult(
                    signal_sent="TERM+KILL", stopped=True, exit_code=cur.exit_code
                )

        return DetachedStopResult(signal_sent="TERM+KILL", stopped=False)

    def get_container_logs(
        self,
        container_id: str,
        *,
        tail: int = 200,
        since: str | None = None,
        max_bytes: int = 65536,
    ) -> LogsResult:
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
        except NotFound:
            return LogsResult(logs="", next_since=since, truncated=False)

        kwargs: dict[str, Any] = {
            "stdout": True,
            "stderr": True,
            "timestamps": True,
            "tail": tail,
        }
        if since:
            try:
                kwargs["since"] = datetime.fromisoformat(since.replace("Z", "+00:00"))
            except ValueError:
                try:
                    kwargs["since"] = int(float(since))
                except ValueError:
                    pass

        raw: bytes = container.logs(**kwargs)
        truncated = False
        if len(raw) > max_bytes:
            raw = raw[-max_bytes:]
            truncated = True
        text = raw.decode("utf-8", errors="replace")

        # Extract last timestamp cursor from Docker log lines (RFC3339Nano prefix)
        next_since = since or datetime.now(UTC).isoformat()
        lines = text.splitlines()
        cleaned_lines: list[str] = []
        last_ts: str | None = None
        for line in lines:
            parts = line.split(" ", 1)
            if parts and "T" in parts[0] and (parts[0].endswith("Z") or "+" in parts[0]):
                last_ts = parts[0]
                cleaned_lines.append(parts[1] if len(parts) > 1 else "")
            else:
                cleaned_lines.append(line)
        if last_ts:
            # Advance slightly by 1 microsecond to avoid duplicating the last line on next poll
            try:
                # Truncate nanoseconds to microseconds for Python fromisoformat
                ts_norm = last_ts.replace("Z", "+00:00")
                if "." in ts_norm:
                    head, rest = ts_norm.split(".", 1)
                    tz_idx = rest.find("+") if "+" in rest else rest.find("-")
                    frac = rest[:tz_idx] if tz_idx != -1 else rest
                    tz_part = rest[tz_idx:] if tz_idx != -1 else ""
                    frac = (frac + "000000")[:6]
                    ts_norm = f"{head}.{frac}{tz_part}"
                dt = datetime.fromisoformat(ts_norm)
                next_since = datetime.fromtimestamp(
                    dt.timestamp() + 0.001, tz=UTC
                ).isoformat()
            except Exception:
                next_since = datetime.now(UTC).isoformat()

        return LogsResult(
            logs="\n".join(cleaned_lines),
            next_since=next_since,
            truncated=truncated,
        )

    def _ensure_helper_image(self) -> str | None:
        """Return the operator-configured helper image. Never substitutes another local image."""
        client = self._get_client()
        try:
            client.images.get(self._helper_image)
            return self._helper_image
        except ImageNotFound:
            pass
        try:
            client.images.pull(self._helper_image)
            return self._helper_image
        except Exception as exc:
            logger.warning("Could not pull helper image %s: %s", self._helper_image, exc)
            return None

    def workspace_size_bytes(self, workspace_path: str) -> int | None:
        ws = Path(workspace_path)
        if not ws.exists():
            return 0
        img = self._ensure_helper_image()
        if not img:
            return None
        client = self._get_client()
        try:
            # Mount ONLY this pod's workspace read-only; du -sk never follows symlinks
            out = client.containers.run(
                img,
                entrypoint=["sh", "-c"],
                command=["set -- $(du -sk /target); echo \"$1\""],
                volumes={str(ws): {"bind": "/target", "mode": "ro"}},
                network_mode="none",
                use_config_proxy=False,
                privileged=False,
                remove=True,
                stderr=False,
            )
            kb_str = out.decode("utf-8", errors="replace").strip().splitlines()[-1].strip()
            return int(kb_str) * 1024
        except Exception as exc:
            logger.debug("Helper workspace size check failed for %s: %s", workspace_path, exc)
            return None

    def cleanup_workspace(self, workspace_path: str) -> tuple[bool, int | None]:
        """Delete root-owned workspace files safely using a short-lived helper container."""
        ws = Path(workspace_path)
        if not ws.exists():
            return False, 0

        size_bytes = self.workspace_size_bytes(workspace_path)
        img = self._ensure_helper_image()
        if img:
            client = self._get_client()
            try:
                # Mount ONLY this pod's workspace; remove contents without following symlinks.
                # `find /target -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +` unlinks symlinks safely.
                client.containers.run(
                    img,
                    entrypoint=["sh", "-c"],
                    command=[
                        "find /target -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +"
                    ],
                    volumes={str(ws): {"bind": "/target", "mode": "rw"}},
                    network_mode="none",
                    use_config_proxy=False,
                    privileged=False,
                    remove=True,
                )
            except Exception as exc:
                logger.warning("Helper cleanup container failed for %s: %s", workspace_path, exc)

        # Now remove the empty directory on host (owned by service user)
        try:
            ws.rmdir()
            return True, size_bytes
        except OSError:
            # Fallback if non-root files remain and helper image wasn't available
            try:
                shutil.rmtree(ws)
                return True, size_bytes
            except OSError as exc:
                raise RigpodError(
                    f"Failed to remove workspace directory {workspace_path}: {exc}. If it holds "
                    f"root-owned files, make sure the helper image {self._helper_image} can be pulled.",
                    status_code=500,
                    code="workspace_cleanup_failed",
                ) from exc

    def start_ssh_daemon(
        self,
        container_id: str,
        *,
        public_key: str,
    ) -> tuple[bool, str]:
        setup_script = r"""
pubkey="$1"
sshd_bin=$(command -v sshd 2>/dev/null || true)
if [ -z "$sshd_bin" ] && [ -x /usr/sbin/sshd ]; then
  sshd_bin=/usr/sbin/sshd
fi
if [ -z "$sshd_bin" ]; then
  echo "NO_SSHD"
  exit 127
fi
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
printf '%s\n' "$pubkey" > /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
if [ ! -f /etc/ssh/ssh_host_ed25519_key ] && command -v ssh-keygen >/dev/null 2>&1; then
  ssh-keygen -A >/dev/null 2>&1 || true
fi
echo "READY:$sshd_bin"
"""
        rc, out_b = self._raw_exec(
            container_id,
            ["sh", "-c", setup_script, "rigpod-ssh-setup", public_key],
            workdir="/",
        )
        out = out_b.decode("utf-8", errors="replace").strip()
        if rc != 0 or "READY:" not in out:
            if "NO_SSHD" in out or rc == 127:
                return (
                    False,
                    "enableSsh requested but `sshd` is not installed in this image; use `rigpod shell` or an image with openssh-server.",
                )
            return False, f"Failed configuring sshd: {out}"

        sshd_bin = out.split("READY:", 1)[1].splitlines()[0].strip()
        self._raw_exec(
            container_id,
            [
                sshd_bin,
                "-D",
                "-e",
                "-o",
                "PermitRootLogin=prohibit-password",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "PubkeyAuthentication=yes",
            ],
            workdir="/",
            detach=True,
        )
        return True, "sshd started on container port 22 (key-only auth)"

    def start_jupyter_server(
        self,
        container_id: str,
        *,
        token: str,
        workdir: str = "/workspace",
    ) -> tuple[bool, str]:
        check_script = r"""
if command -v jupyter >/dev/null 2>&1; then
  if jupyter lab --version >/dev/null 2>&1; then
    echo "LAB"
    exit 0
  elif jupyter notebook --version >/dev/null 2>&1; then
    echo "NOTEBOOK"
    exit 0
  fi
fi
echo "NO_JUPYTER"
exit 127
"""
        rc, out_b = self._raw_exec(container_id, ["sh", "-c", check_script], workdir="/")
        mode = out_b.decode("utf-8", errors="replace").strip().splitlines()[-1] if out_b else ""
        if rc != 0 or mode not in ("LAB", "NOTEBOOK"):
            return (
                False,
                "enableJupyter requested but `jupyter` is not installed in this image; install jupyterlab or use a Jupyter-enabled image.",
            )

        subcmd = "lab" if mode == "LAB" else "notebook"
        self._raw_exec(
            container_id,
            ["sh", "-c", _JUPYTER_SCRIPT, "rigpod-jupyter", subcmd, workdir],
            workdir=workdir,
            env={"JUPYTER_TOKEN": token},
            detach=True,
        )
        return True, f"Jupyter {subcmd} started on container port 8888"

    def iter_container_events(
        self, stop_event: threading.Event
    ) -> Iterator[ContainerEvent]:
        client = self._get_client()
        events = client.events(
            decode=True,
            filters={"type": "container", "label": f"{MANAGED_LABEL}=true"},
        )
        try:
            for ev in events:
                if stop_event.is_set():
                    break
                action = str(ev.get("Action") or ev.get("status") or "")
                if action not in ("start", "die", "stop", "destroy", "oom"):
                    continue
                actor = ev.get("Actor") or {}
                cid = str(actor.get("ID") or ev.get("id") or "")
                attrs = actor.get("Attributes") or {}
                pod_id = attrs.get(POD_ID_LABEL)
                worker_id = attrs.get(WORKER_ID_LABEL)
                endpoint_id = attrs.get(ENDPOINT_ID_LABEL)
                instance_id = attrs.get(INSTANCE_ID_LABEL)
                ec_raw = attrs.get("exitCode")
                ec = int(ec_raw) if ec_raw is not None and str(ec_raw).lstrip("-").isdigit() else None
                yield ContainerEvent(
                    action=action,
                    container_id=cid,
                    pod_id=pod_id,
                    exit_code=ec,
                    worker_id=worker_id,
                    endpoint_id=endpoint_id,
                    instance_id=instance_id,
                )
        finally:
            try:
                events.close()
            except Exception:
                pass


def format_shell_command(container_id: str, shell: str = "/bin/sh") -> list[str]:
    return ["docker", "exec", "-it", container_id, shell]


def quote_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)
