"""Deterministic FakeRuntime and FakeGpuProvider for unit & failure testing."""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rigpod.db import utc_now_iso
from rigpod.gpu import RawGpuInfo
from rigpod.models import (
    DiskCapacity,
    PortMapping,
    PullProgress,
    parse_port_spec,
)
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


@dataclass
class FakeProcess:
    job_id: str
    job_dir: str
    command: list[str]
    pid: int
    starttime: str
    alive: bool = True
    exit_code: int | None = None
    output: str = ""
    ignores_term: bool = False
    signals_received: list[str] = field(default_factory=list)


@dataclass
class FakeContainer:
    spec: ContainerSpec | WorkerContainerSpec
    container_id: str
    status: str = "running"
    running: bool = True
    exit_code: int | None = None
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str | None = None
    oom_killed: bool = False
    logs: str = "container started\n"
    processes: dict[str, FakeProcess] = field(default_factory=dict)
    managed: bool = True
    container_ip: str | None = None


class FakeGpuProvider:
    def __init__(
        self,
        *,
        gpus: list[RawGpuInfo] | None = None,
        mem_total_mb: int = 32768,
        mem_avail_mb: int = 24576,
        free_disk_gb: float = 200.0,
        cdi_uuids: set[str] | None = None,
    ) -> None:
        self.gpus = (
            gpus
            if gpus is not None
            else [
                RawGpuInfo(
                    index=0,
                    uuid="GPU-11111111-1111-1111-1111-111111111111",
                    name="NVIDIA GeForce RTX 3090",
                    memory_total_mb=24576,
                    memory_used_mb=256,
                    memory_free_mb=24320,
                    utilization_percent=1,
                    temperature_c=35,
                    cdi_available=True,
                )
            ]
        )
        self.mem_total_mb = mem_total_mb
        self.mem_avail_mb = mem_avail_mb
        self.free_disk_gb = free_disk_gb
        self.cdi_uuids = (
            cdi_uuids if cdi_uuids is not None else {g.uuid for g in self.gpus if g.cdi_available}
        )

    def list_gpus(self) -> list[RawGpuInfo]:
        return list(self.gpus)

    def detect_cdi_uuids(self) -> set[str]:
        return set(self.cdi_uuids)

    def host_memory_mb(self) -> tuple[int, int]:
        return self.mem_total_mb, self.mem_avail_mb

    def cpu_count(self) -> int:
        return 12

    def disk_capacity(self, path: Path) -> DiskCapacity:
        return DiskCapacity(
            path=str(path),
            totalGb=500.0,
            freeGb=self.free_disk_gb,
            usedGb=max(0.0, 500.0 - self.free_disk_gb),
        )

    def hostname(self) -> str:
        return "test-gpu-box"


class FakeRuntime:
    """In-memory ContainerRuntime with hooks for fault injection."""

    def __init__(self) -> None:
        self.docker_available = True
        self.images: set[str] = {"nvidia/cuda:12.4.1-base-ubuntu22.04", "ubuntu:22.04"}
        self.containers: dict[str, FakeContainer] = {}
        self.pull_delay: float = 0.0
        self.pull_error: Exception | None = None
        self.pull_gate: threading.Event | None = None
        self.gpu_probe_ok: bool = True
        self.gpu_probe_detail: str = "Verified via fake nvidia-smi"
        self.exec_times_out: bool = False
        self.next_pid: int = 100
        self.created_specs: list[ContainerSpec] = []
        self.created_worker_specs: list[WorkerContainerSpec] = []
        self.cleaned_workspaces: list[str] = []
        self.pull_auth_configs: list[tuple[str, dict[str, str] | None]] = []
        self.ssh_available: bool = True
        self.jupyter_available: bool = True
        self.ssh_calls: list[tuple[str, str]] = []
        self.jupyter_calls: list[tuple[str, str]] = []
        self.worker_container_ip: str = "172.30.240.10"
        self.bridge_reachable: bool = True
        self.network_ensured_count: int = 0
        self.bridge_probe_count: int = 0
        self.next_network_recreated: bool = False
        self._lock = threading.RLock()

    def info(self) -> RuntimeInfo:
        return RuntimeInfo(
            docker_available=self.docker_available,
            docker_version="29.0.0-fake",
            docker_root_dir="/var/lib/docker",
            selinux_enforcing=False,
        )

    def image_exists(self, image: str) -> bool:
        with self._lock:
            return image in self.images

    def pull_image(
        self,
        image: str,
        on_progress: Callable[[PullProgress], None] | None = None,
        auth_config: dict[str, str] | None = None,
    ) -> None:
        self.pull_auth_configs.append((image, auth_config))
        if on_progress:
            on_progress(
                PullProgress(
                    status="pulling",
                    message=f"Pulling {image}",
                    completedBytes=50,
                    totalBytes=100,
                    percent=50.0,
                    layersDone=1,
                    layersTotal=2,
                )
            )
        if self.pull_gate is not None:
            self.pull_gate.wait(timeout=5.0)
        if self.pull_delay > 0:
            time.sleep(self.pull_delay)
        if self.pull_error is not None:
            raise self.pull_error
        with self._lock:
            self.images.add(image)
        if on_progress:
            on_progress(
                PullProgress(
                    status="complete",
                    message=f"Pulled {image}",
                    completedBytes=100,
                    totalBytes=100,
                    percent=100.0,
                    layersDone=2,
                    layersTotal=2,
                )
            )

    def _to_state(self, fc: FakeContainer) -> ContainerState:
        ports: list[PortMapping] = []
        if isinstance(fc.spec, ContainerSpec) and fc.running:
            for idx, pspec in enumerate(fc.spec.ports_spec):
                cport, proto, stype = parse_port_spec(pspec)
                hport = 32000 + idx
                host_ip = fc.spec.port_bind_address
                url = f"{stype}://{host_ip}:{hport}" if stype in ("http", "https") else f"{host_ip}:{hport}"
                tunnel = (
                    f"ssh -N -L {hport}:127.0.0.1:{hport} gpu"
                    if host_ip == "127.0.0.1"
                    else None
                )
                ports.append(
                    PortMapping(
                        containerPort=cport,
                        protocol=proto,
                        serviceType=stype,
                        hostIp=host_ip,
                        hostPort=hport,
                        hostUrl=url,
                        sshTunnelCommand=tunnel,
                    )
                )
        is_worker = isinstance(fc.spec, WorkerContainerSpec)
        return ContainerState(
            container_id=fc.container_id,
            container_name=fc.spec.container_name,
            pod_id=(fc.spec.pod_id if (fc.managed and not is_worker) else None),
            worker_id=(fc.spec.worker_id if (fc.managed and is_worker) else None),
            endpoint_id=(fc.spec.endpoint_id if (fc.managed and is_worker) else None),
            instance_id=fc.spec.instance_id,
            container_ip=fc.container_ip,
            status=fc.status,
            running=fc.running,
            exit_code=fc.exit_code,
            started_at=fc.started_at,
            finished_at=fc.finished_at,
            oom_killed=fc.oom_killed,
            ports=ports,
        )

    def ensure_serverless_network(
        self,
        *,
        network_name: str,
        bridge_name: str,
        subnet: str,
        gateway: str,
    ) -> tuple[str, bool]:
        self.network_ensured_count += 1
        recreated = self.next_network_recreated
        self.next_network_recreated = False
        return gateway, recreated

    def create_and_start_worker_container(
        self, spec: WorkerContainerSpec
    ) -> ContainerState:
        with self._lock:
            effective_spec = spec
            if not spec.gpu_uuids:
                effective_env = dict(spec.env)
                effective_env["NVIDIA_VISIBLE_DEVICES"] = "void"
                effective_spec = WorkerContainerSpec(**{**spec.__dict__, "env": effective_env})
            self.created_worker_specs.append(effective_spec)
            cid = f"fake-wrk-{uuid.uuid4().hex[:10]}"
            fc = FakeContainer(
                spec=effective_spec,
                container_id=cid,
                container_ip=self.worker_container_ip,
            )
            self.containers[cid] = fc
            return self._to_state(fc)

    def check_bridge_reachability(
        self,
        *,
        network_name: str,
        gateway_ip: str,
        port: int,
        preferred_image: str | None = None,
    ) -> tuple[bool, str]:
        self.bridge_probe_count += 1
        if self.bridge_reachable:
            return True, f"Fake bridge reachable at {gateway_ip}:{port}"
        return False, "Fake bridge unreachable"

    def create_and_start_container(self, spec: ContainerSpec) -> ContainerState:
        with self._lock:
            ws = Path(spec.workspace_host_path)
            ws.mkdir(parents=True, exist_ok=True)
            # Record effective env including CPU isolation
            effective_spec = spec
            if not spec.gpu_uuids:
                effective_env = dict(spec.env)
                effective_env["NVIDIA_VISIBLE_DEVICES"] = "void"
                effective_spec = ContainerSpec(**{**spec.__dict__, "env": effective_env})
            self.created_specs.append(effective_spec)
            cid = f"fake-{uuid.uuid4().hex[:12]}"
            fc = FakeContainer(spec=effective_spec, container_id=cid)
            self.containers[cid] = fc
            return self._to_state(fc)

    def start_container(self, container_id: str) -> ContainerState:
        with self._lock:
            fc = self.containers.get(container_id)
            if fc is None:
                from rigpod.errors import ConflictError

                raise ConflictError("Container missing", details={"containerMissing": True})
            fc.running = True
            fc.status = "running"
            fc.exit_code = None
            fc.started_at = utc_now_iso()
            fc.finished_at = None
            return self._to_state(fc)

    def stop_container(self, container_id: str, timeout: int = 10) -> ContainerState:
        with self._lock:
            fc = self.containers.get(container_id)
            if fc is None:
                return ContainerState(
                    container_id=container_id,
                    container_name="",
                    pod_id=None,
                    status="removed",
                    running=False,
                )
            fc.running = False
            fc.status = "exited"
            fc.exit_code = 0
            fc.finished_at = utc_now_iso()
            for p in fc.processes.values():
                p.alive = False
            return self._to_state(fc)

    def remove_container(self, container_id: str, force: bool = True) -> bool:
        with self._lock:
            return self.containers.pop(container_id, None) is not None

    def inspect_container(self, container_id: str) -> ContainerState | None:
        with self._lock:
            fc = self.containers.get(container_id)
            return self._to_state(fc) if fc is not None else None

    def list_managed_containers(self) -> list[ContainerState]:
        with self._lock:
            return [self._to_state(fc) for fc in self.containers.values() if fc.managed]

    def probe_gpu(
        self, container_id: str, expected_uuids: list[str], timeout: int = 15
    ) -> tuple[bool, str]:
        return self.gpu_probe_ok, self.gpu_probe_detail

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
        if self.exec_times_out:
            return ExecResult(
                exit_code=None,
                output="partial output before timeout",
                truncated=False,
                timed_out=True,
                duration_ms=timeout_seconds * 1000,
            )
        out = f"ran {' '.join(command)} in {workdir}\n"
        truncated = len(out.encode()) > max_output_bytes
        if truncated:
            out = out[:max_output_bytes]
        return ExecResult(
            exit_code=0,
            output=out,
            truncated=truncated,
            timed_out=False,
            duration_ms=12,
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
        with self._lock:
            fc = self.containers[container_id]
            self.next_pid += 1
            pid = self.next_pid
            starttime = str(100000 + pid)
            ignores_term = "IGNORE_TERM" in " ".join(command)
            fp = FakeProcess(
                job_id=job_id,
                job_dir=job_dir,
                command=list(command),
                pid=pid,
                starttime=starttime,
                alive=True,
                output=f"started {job_id}\n",
                ignores_term=ignores_term,
            )
            fc.processes[job_dir] = fp
            return DetachedStartResult(pid=pid, proc_starttime=starttime)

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
        with self._lock:
            fc = self.containers[container_id]
            fp = fc.processes.get(job_dir)
            if fp is None:
                return DetachedInspectResult(
                    pid=expected_pid,
                    proc_starttime=expected_starttime,
                    alive=False,
                    exit_code=None,
                    output_tail="",
                    output_truncated=False,
                )
            # Check PID + starttime match for alive
            alive = fp.alive
            if expected_starttime and fp.starttime != expected_starttime:
                alive = False
            lines = fp.output.splitlines(keepends=True)
            tail = "".join(lines[-tail_lines:]) if tail_lines > 0 else ""
            truncated = len(tail.encode()) > max_bytes or (tail_lines > 0 and len(lines) > tail_lines)
            if max_bytes > 0 and len(tail.encode()) > max_bytes:
                tail = tail.encode()[-max_bytes:].decode("utf-8", errors="replace")
            return DetachedInspectResult(
                pid=fp.pid,
                proc_starttime=fp.starttime,
                alive=alive,
                exit_code=fp.exit_code,
                output_tail=tail,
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
        with self._lock:
            fc = self.containers[container_id]
            fp = fc.processes.get(job_dir)
            if fp is None or not fp.alive:
                return DetachedStopResult(
                    signal_sent="ALREADY_EXITED",
                    stopped=True,
                    exit_code=fp.exit_code if fp else None,
                )
            if expected_starttime and fp.starttime != expected_starttime:
                return DetachedStopResult(signal_sent="PID_MISMATCH", stopped=True)
            fp.signals_received.append("TERM")
            if not fp.ignores_term:
                fp.alive = False
                fp.exit_code = 143
                return DetachedStopResult(signal_sent="TERM", stopped=True, exit_code=143)
            fp.signals_received.append("KILL")
            fp.alive = False
            fp.exit_code = 137
            return DetachedStopResult(signal_sent="TERM+KILL", stopped=True, exit_code=137)

    def get_container_logs(
        self,
        container_id: str,
        *,
        tail: int = 200,
        since: str | None = None,
        max_bytes: int = 65536,
    ) -> LogsResult:
        with self._lock:
            fc = self.containers.get(container_id)
            if fc is None:
                return LogsResult(logs="", next_since=since, truncated=False)
            text = fc.logs
            truncated = len(text.encode()) > max_bytes
            if truncated:
                text = text[-max_bytes:]
            return LogsResult(logs=text, next_since=utc_now_iso(), truncated=truncated)

    def workspace_size_bytes(
        self, workspace_path: str, preferred_image: str | None = None
    ) -> int | None:
        ws = Path(workspace_path)
        if not ws.exists():
            return 0
        total = 0
        # Never follow symlinks when computing size
        for root, _dirs, files in os.walk(ws, followlinks=False):
            for fname in files:
                fpath = Path(root) / fname
                if not fpath.is_symlink():
                    try:
                        total += fpath.stat().st_size
                    except OSError:
                        pass
        return total

    def cleanup_workspace(
        self, workspace_path: str, preferred_image: str | None = None
    ) -> tuple[bool, int | None]:
        ws = Path(workspace_path)
        if not ws.exists():
            return False, 0
        size = self.workspace_size_bytes(workspace_path)
        # Safely remove workspace contents without following symlinks (mirrors helper container)
        for child in list(ws.iterdir()):
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
        ws.rmdir()
        self.cleaned_workspaces.append(workspace_path)
        return True, size

    def start_ssh_daemon(
        self, container_id: str, *, public_key: str
    ) -> tuple[bool, str]:
        self.ssh_calls.append((container_id, public_key))
        if not self.ssh_available:
            return False, "sshd not installed in fake image"
        return True, "sshd started on port 22"

    def start_jupyter_server(
        self, container_id: str, *, token: str, workdir: str = "/workspace"
    ) -> tuple[bool, str]:
        self.jupyter_calls.append((container_id, token))
        if not self.jupyter_available:
            return False, "jupyter not installed in fake image"
        return True, "Jupyter lab started on port 8888"

    def iter_container_events(
        self, stop_event: threading.Event
    ) -> Iterator[ContainerEvent]:
        stop_event.wait()
        return iter(())
