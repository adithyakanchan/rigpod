"""Configuration loading for rigpod."""

from __future__ import annotations

import hashlib
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Helper containers mount user data, so the image is pinned to reviewed content, not just a tag.
DEFAULT_HELPER_IMAGE = (
    "alpine:3.24.4@sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf"
)


@dataclass(frozen=True)
class ExtraMount:
    """Owner-configured read-only/read-write extra bind mount (never settable via tools)."""

    host_path: str
    container_path: str
    read_only: bool = True


def default_socket_path() -> Path:
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        return Path(xdg_runtime) / "rigpod" / "rigpod.sock"
    return Path.home() / ".local" / "state" / "rigpod" / "rigpod.sock"


def default_data_root() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "rigpod"
    return Path.home() / ".local" / "share" / "rigpod"


def default_config_path() -> Path:
    env_cfg = os.environ.get("RIGPOD_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser()
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    if xdg_cfg:
        return Path(xdg_cfg) / "rigpod" / "config.toml"
    return Path.home() / ".config" / "rigpod" / "config.toml"


@dataclass
class RigpodConfig:
    data_root: Path = field(default_factory=default_data_root)
    socket_path: Path = field(default_factory=default_socket_path)
    port_bind_address: str = "127.0.0.1"
    ssh_host: str | None = None
    default_shm_mb: int = 8192
    default_pids_limit: int = 4096
    default_memory_limit_mb: int | None = None
    log_max_size: str = "50m"
    log_max_file: str = "3"
    no_new_privileges: bool = False
    min_free_disk_gb: float = 5.0
    reconcile_interval_seconds: float = 10.0
    helper_image: str = DEFAULT_HELPER_IMAGE
    # Docker's client config can hold proxy URLs with passwords, which Docker would copy into pods.
    inject_docker_proxy: bool = False
    gpu_probe_timeout_seconds: int = 15
    default_ssh_public_key: str | None = None
    serverless_bridge_name: str = "rigpod0"
    serverless_network_name: str = "rigpod-serverless"
    serverless_subnet: str = "172.30.240.0/24"
    serverless_gateway: str = "172.30.240.1"
    serverless_callback_port: int = 18787
    serverless_max_payload_bytes: int = 10 * 1024 * 1024
    serverless_max_queued_jobs_per_endpoint: int = 1000
    serverless_max_total_workers: int = 16
    serverless_min_residency_seconds: int = 30
    serverless_cancel_grace_seconds: int = 15
    serverless_autoscale_interval_seconds: float = 2.0
    extra_mounts: list[ExtraMount] = field(default_factory=list)

    @property
    def db_path(self) -> Path:
        return self.data_root / "rigpod.db"

    @property
    def workspaces_dir(self) -> Path:
        return self.data_root / "workspaces"

    @property
    def volumes_dir(self) -> Path:
        return self.data_root / "volumes"

    @property
    def master_key_path(self) -> Path:
        return self.data_root / ".master.key"

    @property
    def instance_id(self) -> str:
        """Stable per-data-root fingerprint used to scope Docker orphan sweeping."""
        return hashlib.sha256(str(self.data_root.resolve()).encode("utf-8")).hexdigest()[:16]

    def ensure_dirs(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.data_root, 0o700)
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.workspaces_dir, 0o700)
        self.volumes_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.volumes_dir, 0o700)

    @classmethod
    def load(cls, config_path: Path | None = None) -> RigpodConfig:
        path = config_path or default_config_path()
        raw: dict[str, Any] = {}
        if path.exists():
            with path.open("rb") as fh:
                raw = tomllib.load(fh)

        def _get(key: str, default: Any) -> Any:
            return raw.get(key, default)

        data_root_val = os.environ.get("RIGPOD_DATA_ROOT") or _get("data_root", None)
        socket_val = os.environ.get("RIGPOD_SOCKET_PATH") or _get("socket_path", None)
        bind_addr = os.environ.get("RIGPOD_PORT_BIND_ADDRESS") or _get(
            "port_bind_address", "127.0.0.1"
        )
        ssh_host = os.environ.get("RIGPOD_SSH_HOST") or _get("ssh_host", None)

        extra_mounts: list[ExtraMount] = []
        for entry in raw.get("extra_mounts", []):
            if not isinstance(entry, dict):
                continue
            host_p = entry.get("host_path")
            cont_p = entry.get("container_path")
            if host_p and cont_p:
                extra_mounts.append(
                    ExtraMount(
                        host_path=str(Path(host_p).expanduser().resolve()),
                        container_path=str(cont_p),
                        read_only=bool(entry.get("read_only", True)),
                    )
                )

        no_new_priv_env = os.environ.get("RIGPOD_NO_NEW_PRIVILEGES")
        if no_new_priv_env is not None:
            no_new_privileges = no_new_priv_env.lower() in ("1", "true", "yes")
        else:
            no_new_privileges = bool(_get("no_new_privileges", False))

        default_shm_mb = int(
            os.environ.get("RIGPOD_DEFAULT_SHM_MB") or _get("default_shm_mb", 8192)
        )
        default_pids_limit = int(
            os.environ.get("RIGPOD_DEFAULT_PIDS_LIMIT") or _get("default_pids_limit", 4096)
        )
        mem_val = os.environ.get("RIGPOD_DEFAULT_MEMORY_LIMIT_MB") or _get(
            "default_memory_limit_mb", None
        )
        default_memory_limit_mb = int(mem_val) if mem_val is not None else None

        min_free_disk_gb = float(
            os.environ.get("RIGPOD_MIN_FREE_DISK_GB") or _get("min_free_disk_gb", 5.0)
        )
        reconcile_interval = float(
            os.environ.get("RIGPOD_RECONCILE_INTERVAL_SECONDS")
            or _get("reconcile_interval_seconds", 10.0)
        )
        helper_image = str(
            os.environ.get("RIGPOD_HELPER_IMAGE") or _get("helper_image", DEFAULT_HELPER_IMAGE)
        )
        default_ssh_pub = os.environ.get("RIGPOD_SSH_PUBLIC_KEY") or _get(
            "default_ssh_public_key", None
        )
        sl_bridge = str(
            os.environ.get("RIGPOD_SERVERLESS_BRIDGE_NAME")
            or _get("serverless_bridge_name", "rigpod0")
        )
        sl_net = str(
            os.environ.get("RIGPOD_SERVERLESS_NETWORK_NAME")
            or _get("serverless_network_name", "rigpod-serverless")
        )
        sl_subnet = str(
            os.environ.get("RIGPOD_SERVERLESS_SUBNET")
            or _get("serverless_subnet", "172.30.240.0/24")
        )
        sl_gateway = str(
            os.environ.get("RIGPOD_SERVERLESS_GATEWAY")
            or _get("serverless_gateway", "172.30.240.1")
        )
        sl_port = int(
            os.environ.get("RIGPOD_SERVERLESS_CALLBACK_PORT")
            or _get("serverless_callback_port", 18787)
        )
        sl_max_bytes = int(
            os.environ.get("RIGPOD_SERVERLESS_MAX_PAYLOAD_BYTES")
            or _get("serverless_max_payload_bytes", 10 * 1024 * 1024)
        )

        return cls(
            data_root=Path(data_root_val).expanduser() if data_root_val else default_data_root(),
            socket_path=Path(socket_val).expanduser() if socket_val else default_socket_path(),
            port_bind_address=str(bind_addr),
            ssh_host=str(ssh_host) if ssh_host else None,
            default_shm_mb=default_shm_mb,
            default_pids_limit=default_pids_limit,
            default_memory_limit_mb=default_memory_limit_mb,
            log_max_size=str(_get("log_max_size", "50m")),
            log_max_file=str(_get("log_max_file", "3")),
            no_new_privileges=no_new_privileges,
            min_free_disk_gb=min_free_disk_gb,
            reconcile_interval_seconds=reconcile_interval,
            helper_image=helper_image,
            inject_docker_proxy=bool(_get("inject_docker_proxy", False)),
            default_ssh_public_key=str(default_ssh_pub) if default_ssh_pub else None,
            serverless_bridge_name=sl_bridge,
            serverless_network_name=sl_net,
            serverless_subnet=sl_subnet,
            serverless_gateway=sl_gateway,
            serverless_callback_port=sl_port,
            serverless_max_payload_bytes=sl_max_bytes,
            extra_mounts=extra_mounts,
        )
