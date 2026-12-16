"""Abstract ContainerRuntime protocol and dataclasses."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Protocol

from rigpod.config import ExtraMount
from rigpod.models import PortMapping, PullProgress


@dataclass
class RuntimeInfo:
    docker_available: bool
    docker_version: str | None = None
    docker_root_dir: str | None = None
    selinux_enforcing: bool = False


@dataclass(frozen=True)
class VolumeBind:
    host_path: str
    container_path: str
    read_only: bool = False


@dataclass
class ContainerSpec:
    pod_id: str
    container_name: str
    image: str
    gpu_uuids: list[str]
    use_cdi: bool
    workspace_host_path: str
    workdir: str
    shm_size_mb: int
    memory_limit_mb: int | None
    cpu_count: float | None
    pids_limit: int
    log_max_size: str
    log_max_file: str
    no_new_privileges: bool
    command: list[str] | None
    keep_alive: bool
    env: dict[str, str]
    ports_spec: list[str]
    port_bind_address: str
    shared_volumes: list[VolumeBind] = field(default_factory=list)
    extra_mounts: list[ExtraMount] = field(default_factory=list)
    instance_id: str | None = None


@dataclass
class WorkerContainerSpec:
    """Dedicated container spec for serverless workers (preserves image WORKDIR/CMD/ENTRYPOINT)."""

    worker_id: str
    endpoint_id: str
    container_name: str
    image: str
    gpu_uuids: list[str]
    use_cdi: bool
    network_name: str
    shm_size_mb: int
    memory_limit_mb: int | None
    cpu_count: float | None
    pids_limit: int
    log_max_size: str
    log_max_file: str
    no_new_privileges: bool = True
    command: list[str] | None = None
    workdir: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    shared_volumes: list[VolumeBind] = field(default_factory=list)
    instance_id: str | None = None


@dataclass
class ContainerState:
    container_id: str
    container_name: str
    pod_id: str | None
    status: str  # Docker status: "created", "running", "exited", "dead", "paused", "removing"
    running: bool
    exit_code: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    oom_killed: bool = False
    error: str | None = None
    ports: list[PortMapping] = field(default_factory=list)
    worker_id: str | None = None
    endpoint_id: str | None = None
    container_ip: str | None = None
    instance_id: str | None = None

    def is_owned_by(self, instance_id: str, owner_id: str) -> bool:
        """Whether this container, found by an ID saved in our database, is really ours.

        A copied data directory holds IDs of another instance's containers. Containers made
        before v0.2.1 have no instance label, so the matching pod/worker label decides.
        """
        if owner_id not in (self.pod_id, self.worker_id):
            return False
        return self.instance_id is None or self.instance_id == instance_id


@dataclass
class ExecResult:
    exit_code: int | None
    output: str
    truncated: bool
    timed_out: bool
    duration_ms: int


@dataclass
class DetachedStartResult:
    pid: int | None
    proc_starttime: str | None


@dataclass
class DetachedInspectResult:
    pid: int | None
    proc_starttime: str | None
    alive: bool
    exit_code: int | None
    output_tail: str
    output_truncated: bool


@dataclass
class DetachedStopResult:
    signal_sent: str | None  # "TERM", "TERM+KILL", "ALREADY_EXITED", "PID_MISMATCH"
    stopped: bool
    exit_code: int | None = None


@dataclass
class LogsResult:
    logs: str
    next_since: str | None
    truncated: bool


@dataclass
class ContainerEvent:
    action: str  # "start", "die", "stop", "destroy", "oom"
    container_id: str
    pod_id: str | None
    exit_code: int | None = None
    worker_id: str | None = None
    endpoint_id: str | None = None
    instance_id: str | None = None


class ContainerRuntime(Protocol):
    def info(self) -> RuntimeInfo: ...

    def image_exists(self, image: str) -> bool: ...

    def pull_image(
        self,
        image: str,
        on_progress: Callable[[PullProgress], None] | None = None,
        auth_config: dict[str, str] | None = None,
    ) -> None: ...

    def create_and_start_container(self, spec: ContainerSpec) -> ContainerState: ...

    def ensure_serverless_network(
        self,
        *,
        network_name: str,
        bridge_name: str,
        subnet: str,
        gateway: str,
    ) -> tuple[str, bool]: ...

    def create_and_start_worker_container(
        self, spec: WorkerContainerSpec
    ) -> ContainerState: ...

    def check_bridge_reachability(
        self,
        *,
        network_name: str,
        gateway_ip: str,
        port: int,
    ) -> tuple[bool, str]: ...

    def start_container(self, container_id: str) -> ContainerState: ...

    def stop_container(self, container_id: str, timeout: int = 10) -> ContainerState: ...

    def remove_container(self, container_id: str, force: bool = True) -> bool: ...

    def inspect_container(self, container_id: str) -> ContainerState | None: ...

    def list_managed_containers(self) -> list[ContainerState]: ...

    def probe_gpu(
        self,
        container_id: str,
        expected_uuids: list[str],
        timeout: int = 15,
    ) -> tuple[bool, str]: ...

    def exec_command(
        self,
        container_id: str,
        command: list[str],
        *,
        workdir: str,
        env: dict[str, str],
        timeout_seconds: int,
        max_output_bytes: int = 65536,
    ) -> ExecResult: ...

    def start_detached_process(
        self,
        container_id: str,
        *,
        job_id: str,
        job_dir: str,
        command: list[str],
        workdir: str,
        env: dict[str, str],
    ) -> DetachedStartResult: ...

    def inspect_detached_process(
        self,
        container_id: str,
        *,
        job_dir: str,
        expected_pid: int | None,
        expected_starttime: str | None,
        tail_lines: int = 100,
        max_bytes: int = 32768,
    ) -> DetachedInspectResult: ...

    def stop_detached_process(
        self,
        container_id: str,
        *,
        job_dir: str,
        expected_pid: int | None,
        expected_starttime: str | None,
        grace_seconds: int = 5,
    ) -> DetachedStopResult: ...

    def get_container_logs(
        self,
        container_id: str,
        *,
        tail: int = 200,
        since: str | None = None,
        max_bytes: int = 65536,
    ) -> LogsResult: ...

    def workspace_size_bytes(self, workspace_path: str) -> int | None: ...

    def cleanup_workspace(self, workspace_path: str) -> tuple[bool, int | None]: ...

    def start_ssh_daemon(
        self,
        container_id: str,
        *,
        public_key: str,
    ) -> tuple[bool, str]: ...

    def start_jupyter_server(
        self,
        container_id: str,
        *,
        token: str,
        workdir: str = "/workspace",
    ) -> tuple[bool, str]: ...

    def iter_container_events(
        self, stop_event: threading.Event
    ) -> Iterator[ContainerEvent]: ...
