"""Core rigpod control plane: pod/process orchestration, GPU scheduling, and reconciler."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any

from rigpod.config import RigpodConfig
from rigpod.db import StateDB, utc_now_iso
from rigpod.errors import (
    ConflictError,
    InsufficientResourcesError,
    RigpodError,
    ValidationError,
)
from rigpod.gpu import GpuProvider, RawGpuInfo, raw_gpu_to_info
from rigpod.models import (
    CapacityResponse,
    CreatePodRequest,
    DeletePodResponse,
    ExecPodRequest,
    ExecPodResponse,
    PodLogsResponse,
    PodResponse,
    PodStatus,
    PortMapping,
    ProcessResponse,
    ProcessStatus,
    PullProgress,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
    canonical_request_fingerprint,
    redact_env,
)
from rigpod.runtime.base import ContainerEvent, ContainerRuntime, ContainerSpec

logger = logging.getLogger(__name__)


class RigpodService:
    """Owns pod state, GPU reservations, background provisioning, and reconciliation."""

    def __init__(
        self,
        config: RigpodConfig,
        db: StateDB,
        runtime: ContainerRuntime,
        gpu_provider: GpuProvider,
    ) -> None:
        self.config = config
        self.db = db
        self.runtime = runtime
        self.gpu_provider = gpu_provider
        self._bg_tasks: dict[str, asyncio.Task[None]] = {}
        self._lifecycle_busy: set[str] = set()
        self._stop_event = threading.Event()
        self._reconcile_task: asyncio.Task[None] | None = None
        self._event_thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        """Start reconciler and Docker event watcher."""
        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()
        await self.reconcile_once(is_startup=True)
        self._reconcile_task = asyncio.create_task(self._periodic_reconcile_loop())
        self._event_thread = threading.Thread(
            target=self._event_watch_loop, name="rigpod-docker-events", daemon=True
        )
        self._event_thread.start()

    async def stop(self) -> None:
        """Stop background loops cleanly."""
        self._stop_event.set()
        if self._reconcile_task is not None:
            self._reconcile_task.cancel()
            try:
                await self._reconcile_task
            except asyncio.CancelledError:
                pass
            self._reconcile_task = None
        for task in list(self._bg_tasks.values()):
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks.values(), return_exceptions=True)
        self._bg_tasks.clear()

    # ------------------------------------------------------------------
    # Capacity
    # ------------------------------------------------------------------

    async def get_capacity(self) -> CapacityResponse:
        rt_info = await asyncio.to_thread(self.runtime.info)
        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        mem_total, mem_avail = await asyncio.to_thread(self.gpu_provider.host_memory_mb)
        cpu_count = self.gpu_provider.cpu_count()
        hostname = self.gpu_provider.hostname()
        data_disk = await asyncio.to_thread(
            self.gpu_provider.disk_capacity, self.config.data_root
        )
        docker_disk = None
        if rt_info.docker_root_dir:
            try:
                docker_disk = await asyncio.to_thread(
                    self.gpu_provider.disk_capacity, Path(rt_info.docker_root_dir)
                )
            except OSError:
                docker_disk = None

        reserved = self.db.get_reserved_gpus()
        gpus = [raw_gpu_to_info(g, reserved.get(g.uuid)) for g in raw_gpus]
        free_gpu_count = sum(1 for g in gpus if g.allocatedPodId is None)
        pods = self.db.list_pods()
        active_pods = sum(
            1
            for p in pods
            if p["status"]
            in (
                PodStatus.PROVISIONING.value,
                PodStatus.STARTING.value,
                PodStatus.RUNNING.value,
            )
        )
        cdi_avail = any(g.cdiAvailable for g in gpus) or bool(
            await asyncio.to_thread(self.gpu_provider.detect_cdi_uuids)
        )

        return CapacityResponse(
            hostname=hostname,
            cpuCount=cpu_count,
            memoryTotalMb=mem_total,
            memoryAvailableMb=mem_avail,
            gpus=gpus,
            freeGpuCount=free_gpu_count,
            totalGpuCount=len(gpus),
            dockerAvailable=rt_info.docker_available,
            dockerVersion=rt_info.docker_version,
            cdiAvailable=cdi_avail,
            dataDisk=data_disk,
            dockerDisk=docker_disk,
            activePodCount=active_pods,
            totalPodCount=len(pods),
        )

    # ------------------------------------------------------------------
    # Pods
    # ------------------------------------------------------------------

    def _compute_gpu_warnings(
        self, assigned_uuids: list[str], raw_gpus: list[RawGpuInfo]
    ) -> list[str]:
        by_uuid = {g.uuid: g for g in raw_gpus}
        warnings: list[str] = []
        for uid in assigned_uuids:
            g = by_uuid.get(uid)
            if not g or g.memory_total_mb <= 0:
                continue
            free_ratio = g.memory_free_mb / g.memory_total_mb
            if g.external_processes or free_ratio < 0.80:
                proc_note = (
                    f" with {len(g.external_processes)} external process(es)"
                    if g.external_processes
                    else ""
                )
                warnings.append(
                    f"GPU {g.index} ({g.name}) has {g.memory_used_mb} MB / {g.memory_total_mb} MB "
                    f"VRAM already in use ({int(free_ratio * 100)}% free){proc_note}."
                )
        return warnings

    async def create_pod(self, req: CreatePodRequest) -> PodResponse:
        mem_total_mb, _ = await asyncio.to_thread(self.gpu_provider.host_memory_mb)
        max_allowed_shm = max(64, int(mem_total_mb * 0.75))
        default_shm = max(64, min(self.config.default_shm_mb, mem_total_mb // 2))
        if req.shmSizeMb is not None:
            if req.shmSizeMb > max_allowed_shm:
                raise ValidationError(
                    f"shmSizeMb ({req.shmSizeMb}) exceeds 75% of host RAM ({max_allowed_shm} MB)"
                )
            shm_size_mb = req.shmSizeMb
        else:
            shm_size_mb = default_shm

        memory_limit_mb = (
            req.memoryLimitMb
            if req.memoryLimitMb is not None
            else (
                self.config.default_memory_limit_mb
                if self.config.default_memory_limit_mb is not None
                else max(256, int(mem_total_mb * 0.90))
            )
        )

        # Disk space check before provisioning
        data_disk = await asyncio.to_thread(
            self.gpu_provider.disk_capacity, self.config.data_root
        )
        if data_disk.freeGb < self.config.min_free_disk_gb:
            raise InsufficientResourcesError(
                f"Insufficient disk space on data root ({data_disk.path}): "
                f"{data_disk.freeGb} GB free < {self.config.min_free_disk_gb} GB minimum."
            )

        rt_info = await asyncio.to_thread(self.runtime.info)
        if not rt_info.docker_available:
            raise RigpodError(
                "Docker daemon is not available", status_code=503, code="docker_unavailable"
            )
        if rt_info.docker_root_dir:
            try:
                docker_disk = await asyncio.to_thread(
                    self.gpu_provider.disk_capacity, Path(rt_info.docker_root_dir)
                )
                if docker_disk.freeGb < self.config.min_free_disk_gb:
                    raise InsufficientResourcesError(
                        f"Insufficient disk space on Docker root ({docker_disk.path}): "
                        f"{docker_disk.freeGb} GB free < {self.config.min_free_disk_gb} GB minimum."
                    )
            except OSError:
                pass

        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        available_uuids = [g.uuid for g in raw_gpus]

        pod_id = f"pod-{uuid.uuid4().hex[:10]}"
        workspace_path = str(self.config.workspaces_dir / pod_id)
        fingerprint = (
            json.dumps(canonical_request_fingerprint(req), sort_keys=True)
            if req.requestKey is not None
            else None
        )

        row, is_new = self.db.create_pod_with_reservation(
            pod_id=pod_id,
            name=req.name,
            image=req.image,
            gpu_count=req.gpuCount,
            requested_gpu_ids=req.gpuIds,
            available_gpu_uuids=available_uuids,
            workdir=req.workdir,
            workspace_path=workspace_path,
            shm_size_mb=shm_size_mb,
            memory_limit_mb=memory_limit_mb,
            cpu_count=req.cpuCount,
            keep_alive=req.keepAlive,
            command=req.command,
            env=req.env,
            ports_spec=req.ports,
            warnings=[],
            request_key=req.requestKey,
            request_fingerprint=fingerprint,
        )

        if not is_new:
            return self._row_to_pod(row)

        assigned_uuids = json.loads(row["assigned_gpu_ids_json"] or "[]")
        warnings = self._compute_gpu_warnings(assigned_uuids, raw_gpus)
        if warnings:
            row = self.db.update_pod(pod_id, warnings_json=json.dumps(warnings))

        task = asyncio.create_task(self._provision_pod(pod_id))
        self._bg_tasks[pod_id] = task
        task.add_done_callback(lambda _t, pid=pod_id: self._bg_tasks.pop(pid, None))

        return self._row_to_pod(row)

    async def _provision_pod(self, pod_id: str) -> None:
        container_id: str | None = None
        try:
            row = self.db.get_pod_or_none(pod_id)
            if row is None:
                return

            image = row["image"]
            exists = await asyncio.to_thread(self.runtime.image_exists, image)
            if not exists:
                def _on_progress(prog: PullProgress) -> None:
                    if self.db.get_pod_or_none(pod_id) is None:
                        return
                    self.db.update_pod(
                        pod_id, pull_progress_json=prog.model_dump_json()
                    )

                await asyncio.to_thread(self.runtime.pull_image, image, _on_progress)
            else:
                self.db.update_pod(
                    pod_id,
                    pull_progress_json=PullProgress(
                        status="cached", message="Image already present locally", percent=100.0
                    ).model_dump_json(),
                )

            # Re-check pod wasn't deleted during image pull
            row = self.db.get_pod_or_none(pod_id)
            if row is None:
                return

            self.db.update_pod(pod_id, status=PodStatus.STARTING.value)
            spec = await self._build_container_spec(row)
            state = await asyncio.to_thread(self.runtime.create_and_start_container, spec)
            container_id = state.container_id

            # Re-check pod wasn't deleted during container start
            if self.db.get_pod_or_none(pod_id) is None:
                await asyncio.to_thread(self.runtime.remove_container, container_id, True)
                return

            assigned_uuids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
            gpu_healthy: bool | None = None
            gpu_detail: str | None = None
            if state.running and assigned_uuids:
                gpu_healthy, gpu_detail = await asyncio.to_thread(
                    self.runtime.probe_gpu,
                    container_id,
                    assigned_uuids,
                    self.config.gpu_probe_timeout_seconds,
                )
                # Re-inspect in case container exited during probe
                fresh = await asyncio.to_thread(self.runtime.inspect_container, container_id)
                if fresh is not None:
                    state = fresh

            ports_json = json.dumps([p.model_dump() for p in state.ports])
            if state.running:
                self.db.update_pod(
                    pod_id,
                    status=PodStatus.RUNNING.value,
                    container_id=state.container_id,
                    container_name=state.container_name,
                    container_started_at=state.started_at,
                    gpu_healthy=(1 if gpu_healthy else 0) if gpu_healthy is not None else None,
                    gpu_health_detail=gpu_detail,
                    ports_bound_json=ports_json,
                    started_at=state.started_at or utc_now_iso(),
                    error=None,
                )
            else:
                # Container exited immediately (e.g. short one-shot command or missing keepAlive)
                self.db.release_gpus_for_pod(pod_id)
                self.db.update_pod(
                    pod_id,
                    status=PodStatus.EXITED.value,
                    container_id=state.container_id,
                    container_name=state.container_name,
                    container_started_at=state.started_at,
                    gpu_healthy=(1 if gpu_healthy else 0) if gpu_healthy is not None else None,
                    gpu_health_detail=gpu_detail,
                    ports_bound_json=ports_json,
                    exit_code=state.exit_code,
                    stopped_at=state.finished_at or utc_now_iso(),
                    error=state.error,
                )

        except asyncio.CancelledError:
            logger.info("Provisioning cancelled for pod %s", pod_id)
            if container_id:
                try:
                    await asyncio.to_thread(self.runtime.remove_container, container_id, True)
                except Exception:
                    pass
            raise
        except Exception as exc:
            logger.exception("Failed provisioning pod %s: %s", pod_id, exc)
            if container_id:
                try:
                    await asyncio.to_thread(self.runtime.remove_container, container_id, True)
                except Exception:
                    pass
            if self.db.get_pod_or_none(pod_id) is not None:
                self.db.release_gpus_for_pod(pod_id)
                self.db.update_pod(
                    pod_id,
                    status=PodStatus.ERROR.value,
                    error=str(exc),
                )

    async def _build_container_spec(self, row: dict[str, Any]) -> ContainerSpec:
        assigned_uuids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
        cdi_uuids = await asyncio.to_thread(self.gpu_provider.detect_cdi_uuids)
        use_cdi = bool(assigned_uuids) and all(u in cdi_uuids for u in assigned_uuids)
        return ContainerSpec(
            pod_id=row["id"],
            container_name=f"rigpod-{row['id']}",
            image=row["image"],
            gpu_uuids=assigned_uuids,
            use_cdi=use_cdi,
            workspace_host_path=row["workspace_path"],
            workdir=row["workdir"],
            shm_size_mb=row["shm_size_mb"],
            memory_limit_mb=row["memory_limit_mb"],
            cpu_count=row["cpu_count"],
            pids_limit=self.config.default_pids_limit,
            log_max_size=self.config.log_max_size,
            log_max_file=self.config.log_max_file,
            no_new_privileges=self.config.no_new_privileges,
            command=json.loads(row["command_json"]) if row["command_json"] else None,
            keep_alive=bool(row["keep_alive"]),
            env=json.loads(row["env_json"] or "{}"),
            ports_spec=json.loads(row["ports_spec_json"] or "[]"),
            port_bind_address=self.config.port_bind_address,
            extra_mounts=self.config.extra_mounts,
        )

    async def list_pods(self, status: str | None = None) -> list[PodResponse]:
        rows = self.db.list_pods(status=status)
        return [self._row_to_pod(r) for r in rows]

    async def get_pod(
        self, pod_id: str, *, include_workspace_size: bool = False
    ) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        ws_size: int | None = None
        if include_workspace_size:
            ws_size = await asyncio.to_thread(
                self.runtime.workspace_size_bytes, row["workspace_path"], row["image"]
            )
        return self._row_to_pod(row, workspace_size_bytes=ws_size)

    async def start_pod(self, pod_id: str, req: StartPodRequest) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        pid = row["id"]
        cur_status = PodStatus(row["status"])

        if cur_status == PodStatus.RUNNING:
            return self._row_to_pod(row)
        if cur_status in (PodStatus.PROVISIONING, PodStatus.STARTING):
            raise ConflictError(f"Pod {pid!r} is currently {cur_status.value}")

        container_id = row["container_id"]
        c_state = (
            await asyncio.to_thread(self.runtime.inspect_container, container_id)
            if container_id
            else None
        )
        prev_gpu_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")

        # Determine whether container must be recreated
        must_recreate = c_state is None
        if not must_recreate and req.gpuIds is not None and req.gpuIds != prev_gpu_ids:
            must_recreate = True

        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        available_uuids = [g.uuid for g in raw_gpus]

        # Check if previously bound GPUs are busy when trying to restart existing container
        if not must_recreate and row["gpu_count"] > 0 and prev_gpu_ids:
            reserved = self.db.get_reserved_gpus()
            if any(
                (u not in available_uuids) or (reserved.get(u) not in (None, pid))
                for u in prev_gpu_ids
            ):
                # Would need different GPU(s), which requires recreating the container!
                free_other = [u for u in available_uuids if reserved.get(u) is None]
                if len(free_other) >= row["gpu_count"]:
                    must_recreate = True
                else:
                    raise InsufficientResourcesError(
                        f"Cannot start pod {pid!r}: its GPU(s) are busy and no other GPU is free."
                    )

        if must_recreate and not req.recreateIfMissing:
            reason = (
                "its container no longer exists in Docker"
                if c_state is None
                else "re-binding to different GPU(s) requires recreating the container"
            )
            raise ConflictError(
                f"Cannot start pod {pid!r} without recreating the container ({reason}), "
                f"which would lose changes on the container disk (/workspace is preserved). "
                f"Pass recreateIfMissing=true to confirm recreation.",
                details={"requiresRecreate": True},
            )

        assigned_uuids = self.db.reserve_gpus_for_existing_pod(
            pod_id=pid,
            gpu_count=row["gpu_count"],
            preferred_gpu_ids=req.gpuIds,
            available_gpu_uuids=available_uuids,
        )
        warnings = self._compute_gpu_warnings(assigned_uuids, raw_gpus)

        self._lifecycle_busy.add(pid)
        try:
            if must_recreate:
                if c_state is not None:
                    await asyncio.to_thread(self.runtime.remove_container, c_state.container_id, True)
                refreshed_row = self.db.get_pod(pid)
                if not await asyncio.to_thread(self.runtime.image_exists, refreshed_row["image"]):
                    await asyncio.to_thread(self.runtime.pull_image, refreshed_row["image"], None)
                spec = await self._build_container_spec(refreshed_row)
                state = await asyncio.to_thread(self.runtime.create_and_start_container, spec)
            else:
                assert container_id is not None
                state = await asyncio.to_thread(self.runtime.start_container, container_id)

            gpu_healthy: bool | None = None
            gpu_detail: str | None = None
            if state.running and assigned_uuids:
                gpu_healthy, gpu_detail = await asyncio.to_thread(
                    self.runtime.probe_gpu,
                    state.container_id,
                    assigned_uuids,
                    self.config.gpu_probe_timeout_seconds,
                )
                fresh = await asyncio.to_thread(self.runtime.inspect_container, state.container_id)
                if fresh is not None:
                    state = fresh

            ports_json = json.dumps([p.model_dump() for p in state.ports])
            if state.running:
                updated = self.db.update_pod(
                    pid,
                    status=PodStatus.RUNNING.value,
                    container_id=state.container_id,
                    container_name=state.container_name,
                    container_started_at=state.started_at,
                    gpu_healthy=(1 if gpu_healthy else 0) if gpu_healthy is not None else None,
                    gpu_health_detail=gpu_detail,
                    ports_bound_json=ports_json,
                    warnings_json=json.dumps(warnings),
                    started_at=state.started_at or utc_now_iso(),
                    stopped_at=None,
                    exit_code=None,
                    error=None,
                )
            else:
                self.db.release_gpus_for_pod(pid)
                updated = self.db.update_pod(
                    pid,
                    status=PodStatus.EXITED.value,
                    container_id=state.container_id,
                    container_name=state.container_name,
                    ports_bound_json=ports_json,
                    exit_code=state.exit_code,
                    stopped_at=state.finished_at or utc_now_iso(),
                    error=state.error,
                )
            return self._row_to_pod(updated)
        except Exception as exc:
            self.db.release_gpus_for_pod(pid)
            self.db.update_pod(pid, status=PodStatus.ERROR.value, error=str(exc))
            raise
        finally:
            self._lifecycle_busy.discard(pid)

    async def stop_pod(self, pod_id: str, req: StopPodRequest) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        pid = row["id"]

        self._lifecycle_busy.add(pid)
        try:
            # Cancel background pull if still provisioning
            bg = self._bg_tasks.pop(pid, None)
            if bg is not None and not bg.done():
                bg.cancel()
                try:
                    await bg
                except (asyncio.CancelledError, Exception):
                    pass
                row = self.db.get_pod(pid)

            container_id = row["container_id"]
            exit_code = row["exit_code"]
            stopped_at = row["stopped_at"] or utc_now_iso()

            if container_id:
                state = await asyncio.to_thread(
                    self.runtime.stop_container, container_id, req.timeoutSeconds
                )
                # Only release GPUs AFTER Docker confirms container is not running!
                if state.running:
                    raise RigpodError(
                        f"Container {container_id} failed to stop",
                        status_code=500,
                        code="container_stop_failed",
                    )
                exit_code = state.exit_code
                stopped_at = state.finished_at or utc_now_iso()

            self.db.interrupt_running_processes(pid)
            self.db.release_gpus_for_pod(pid)
            updated = self.db.update_pod(
                pid,
                status=PodStatus.EXITED.value,
                exit_code=exit_code,
                stopped_at=stopped_at,
                ports_bound_json="[]",
            )
            return self._row_to_pod(updated)
        finally:
            self._lifecycle_busy.discard(pid)

    async def delete_pod(self, pod_id: str) -> DeletePodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        pid = row["id"]

        self._lifecycle_busy.add(pid)
        try:
            bg = self._bg_tasks.pop(pid, None)
            if bg is not None and not bg.done():
                bg.cancel()
                try:
                    await bg
                except (asyncio.CancelledError, Exception):
                    pass
                row = self.db.get_pod_or_none(pid) or row

            deleted_container = False
            container_id = row["container_id"]
            if container_id:
                deleted_container = await asyncio.to_thread(
                    self.runtime.remove_container, container_id, True
                )

            interrupted = self.db.interrupt_running_processes(pid)
            released_gpus = self.db.release_gpus_for_pod(pid)

            deleted_ws, removed_bytes = await asyncio.to_thread(
                self.runtime.cleanup_workspace, row["workspace_path"], row["image"]
            )

            self.db.delete_pod_record(pid)
            return DeletePodResponse(
                podId=pid,
                name=row["name"],
                deletedContainer=deleted_container,
                containerId=container_id,
                deletedWorkspace=deleted_ws,
                workspacePath=row["workspace_path"],
                removedWorkspaceBytes=removed_bytes,
                releasedGpuIds=released_gpus,
                interruptedProcessIds=interrupted,
            )
        finally:
            self._lifecycle_busy.discard(pid)

    # ------------------------------------------------------------------
    # Exec, logs, and detached processes
    # ------------------------------------------------------------------

    def _require_running_pod(self, pod_id: str) -> dict[str, Any]:
        row = self.db.get_pod_by_name_or_id(pod_id)
        if row["status"] != PodStatus.RUNNING.value or not row["container_id"]:
            raise ConflictError(
                f"Pod {row['id']!r} is not RUNNING (status={row['status']})"
            )
        return row

    async def exec_pod(self, pod_id: str, req: ExecPodRequest) -> ExecPodResponse:
        row = self._require_running_pod(pod_id)
        workdir = req.workdir or row["workdir"]
        res = await asyncio.to_thread(
            self.runtime.exec_command,
            row["container_id"],
            req.command,
            workdir=workdir,
            env=req.env,
            timeout_seconds=req.timeoutSeconds,
        )
        return ExecPodResponse(
            podId=row["id"],
            exitCode=res.exit_code,
            output=res.output,
            truncated=res.truncated,
            timedOut=res.timed_out,
            durationMs=res.duration_ms,
        )

    async def stream_pod_logs(
        self,
        pod_id: str,
        *,
        tail: int = 200,
        since: str | None = None,
        max_bytes: int = 65536,
    ) -> PodLogsResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        if not row["container_id"]:
            return PodLogsResponse(podId=row["id"], logs="", nextSince=since, truncated=False)
        res = await asyncio.to_thread(
            self.runtime.get_container_logs,
            row["container_id"],
            tail=min(max(1, tail), 2000),
            since=since,
            max_bytes=min(max(1024, max_bytes), 262144),
        )
        return PodLogsResponse(
            podId=row["id"],
            logs=res.logs,
            nextSince=res.next_since,
            truncated=res.truncated,
        )

    async def start_process(
        self, pod_id: str, req: StartProcessRequest
    ) -> ProcessResponse:
        row = self._require_running_pod(pod_id)
        pid = row["id"]
        process_id = f"proc-{uuid.uuid4().hex[:10]}"
        job_dir = f"/tmp/.rigpod-jobs/{process_id}"
        workdir = req.workdir or row["workdir"]

        started = await asyncio.to_thread(
            self.runtime.start_detached_process,
            row["container_id"],
            job_id=process_id,
            job_dir=job_dir,
            command=req.command,
            workdir=workdir,
            env=req.env,
        )
        proc_row = self.db.insert_process(
            process_id=process_id,
            pod_id=pid,
            name=req.name,
            command=req.command,
            workdir=workdir,
            pid=started.pid,
            proc_starttime=started.proc_starttime,
            container_started_at=row["container_started_at"],
            job_dir=job_dir,
        )
        return self._row_to_process(proc_row)

    async def _refresh_process(
        self,
        pod_row: dict[str, Any],
        proc_row: dict[str, Any],
        *,
        tail_lines: int = 0,
        max_bytes: int = 0,
    ) -> ProcessResponse:
        container_id = pod_row["container_id"]
        pod_running = pod_row["status"] == PodStatus.RUNNING.value and bool(container_id)
        same_container_boot = (
            proc_row["container_started_at"] is None
            or pod_row["container_started_at"] is None
            or proc_row["container_started_at"] == pod_row["container_started_at"]
        )

        if not pod_running or not same_container_boot:
            if proc_row["status"] == ProcessStatus.RUNNING.value:
                proc_row = self.db.update_process(
                    proc_row["id"],
                    status=ProcessStatus.INTERRUPTED.value,
                    finished_at=utc_now_iso(),
                )
            return self._row_to_process(proc_row)

        assert container_id is not None
        inspected = await asyncio.to_thread(
            self.runtime.inspect_detached_process,
            container_id,
            job_dir=proc_row["job_dir"],
            expected_pid=proc_row["pid"],
            expected_starttime=proc_row["proc_starttime"],
            tail_lines=tail_lines,
            max_bytes=max_bytes,
        )

        updates: dict[str, Any] = {}
        if proc_row["pid"] is None and inspected.pid is not None:
            updates["pid"] = inspected.pid
        if proc_row["proc_starttime"] is None and inspected.proc_starttime is not None:
            updates["proc_starttime"] = inspected.proc_starttime

        if proc_row["status"] == ProcessStatus.RUNNING.value and not inspected.alive:
            if inspected.exit_code is not None:
                updates["exit_code"] = inspected.exit_code
                updates["status"] = (
                    ProcessStatus.COMPLETED.value
                    if inspected.exit_code == 0
                    else ProcessStatus.FAILED.value
                )
                updates["finished_at"] = utc_now_iso()
            else:
                updates["status"] = ProcessStatus.INTERRUPTED.value
                updates["finished_at"] = utc_now_iso()

        if updates:
            proc_row = self.db.update_process(proc_row["id"], **updates)

        return self._row_to_process(
            proc_row,
            output_tail=inspected.output_tail if tail_lines > 0 else None,
            output_truncated=inspected.output_truncated if tail_lines > 0 else False,
        )

    async def list_processes(self, pod_id: str) -> list[ProcessResponse]:
        pod_row = self.db.get_pod_by_name_or_id(pod_id)
        procs = self.db.list_processes(pod_row["id"])
        results: list[ProcessResponse] = []
        for p in procs:
            results.append(await self._refresh_process(pod_row, p, tail_lines=0, max_bytes=0))
        return results

    async def get_process(
        self,
        pod_id: str,
        process_id: str,
        *,
        tail_lines: int = 100,
        max_bytes: int = 32768,
    ) -> ProcessResponse:
        pod_row = self.db.get_pod_by_name_or_id(pod_id)
        proc_row = self.db.get_process(pod_row["id"], process_id)
        return await self._refresh_process(
            pod_row,
            proc_row,
            tail_lines=min(max(0, tail_lines), 2000),
            max_bytes=min(max(0, max_bytes), 262144),
        )

    async def stop_process(
        self, pod_id: str, process_id: str, req: StopProcessRequest
    ) -> ProcessResponse:
        pod_row = self.db.get_pod_by_name_or_id(pod_id)
        proc_row = self.db.get_process(pod_row["id"], process_id)

        if pod_row["status"] != PodStatus.RUNNING.value or not pod_row["container_id"]:
            if proc_row["status"] == ProcessStatus.RUNNING.value:
                proc_row = self.db.update_process(
                    process_id,
                    status=ProcessStatus.INTERRUPTED.value,
                    finished_at=utc_now_iso(),
                )
            return self._row_to_process(proc_row, signal_sent="POD_NOT_RUNNING")

        if proc_row["status"] != ProcessStatus.RUNNING.value:
            return self._row_to_process(proc_row, signal_sent="ALREADY_TERMINAL")

        stop_res = await asyncio.to_thread(
            self.runtime.stop_detached_process,
            pod_row["container_id"],
            job_dir=proc_row["job_dir"],
            expected_pid=proc_row["pid"],
            expected_starttime=proc_row["proc_starttime"],
            grace_seconds=req.graceSeconds,
        )

        if stop_res.signal_sent == "ALREADY_EXITED" and stop_res.exit_code is not None:
            new_status = (
                ProcessStatus.COMPLETED.value
                if stop_res.exit_code == 0
                else ProcessStatus.FAILED.value
            )
            proc_row = self.db.update_process(
                process_id,
                status=new_status,
                exit_code=stop_res.exit_code,
                finished_at=utc_now_iso(),
            )
        else:
            proc_row = self.db.update_process(
                process_id,
                status=ProcessStatus.STOPPED.value,
                exit_code=stop_res.exit_code,
                finished_at=utc_now_iso(),
            )

        return self._row_to_process(proc_row, signal_sent=stop_res.signal_sent)

    # ------------------------------------------------------------------
    # Reconciler
    # ------------------------------------------------------------------

    async def reconcile_once(self, *, is_startup: bool = False) -> None:
        """Reconcile SQLite state with Docker Engine for rigpod-managed containers only."""
        try:
            managed = await asyncio.to_thread(self.runtime.list_managed_containers)
        except Exception as exc:
            logger.warning("Reconciler could not list Docker containers: %s", exc)
            return

        by_cid = {c.container_id: c for c in managed}
        by_pod_id = {c.pod_id: c for c in managed if c.pod_id}

        pods = self.db.list_pods()
        for row in pods:
            pid = row["id"]
            status = PodStatus(row["status"])
            cid = row["container_id"]
            c_state = by_cid.get(cid) if cid else by_pod_id.get(pid)

            # Active in-process provisioning or lifecycle transition owns this pod for now
            if pid in self._lifecycle_busy or (pid in self._bg_tasks and not self._bg_tasks[pid].done()):
                continue

            if status in (PodStatus.PROVISIONING, PodStatus.STARTING):
                if c_state is not None and c_state.running:
                    self.db.update_pod(
                        pid,
                        status=PodStatus.RUNNING.value,
                        container_id=c_state.container_id,
                        container_name=c_state.container_name,
                        container_started_at=c_state.started_at,
                        ports_bound_json=json.dumps([p.model_dump() for p in c_state.ports]),
                        started_at=row["started_at"] or c_state.started_at or utc_now_iso(),
                    )
                else:
                    # Service restarted mid-pull or mid-start before container became running
                    self.db.interrupt_running_processes(pid)
                    self.db.release_gpus_for_pod(pid)
                    err_msg = (
                        "Service restarted during provisioning"
                        if is_startup
                        else "Provisioning did not complete"
                    )
                    self.db.update_pod(
                        pid,
                        status=PodStatus.ERROR.value,
                        container_id=c_state.container_id if c_state else None,
                        error=row["error"] or err_msg,
                        stopped_at=utc_now_iso(),
                    )
                continue

            if status == PodStatus.RUNNING:
                if c_state is None:
                    # Container was deleted outside rigpod!
                    self.db.interrupt_running_processes(pid)
                    self.db.release_gpus_for_pod(pid)
                    self.db.update_pod(
                        pid,
                        status=PodStatus.EXITED.value,
                        container_id=None,
                        ports_bound_json="[]",
                        error="Container was removed outside rigpod",
                        stopped_at=utc_now_iso(),
                    )
                elif not c_state.running:
                    self.db.interrupt_running_processes(pid)
                    self.db.release_gpus_for_pod(pid)
                    err_msg = (
                        "Container killed by OOM"
                        if c_state.oom_killed
                        else c_state.error
                    )
                    self.db.update_pod(
                        pid,
                        status=PodStatus.EXITED.value,
                        exit_code=c_state.exit_code,
                        ports_bound_json="[]",
                        stopped_at=c_state.finished_at or utc_now_iso(),
                        error=err_msg,
                    )
                else:
                    # Container is still running; keep ports and started_at synced
                    ports_json = json.dumps([p.model_dump() for p in c_state.ports])
                    if (
                        ports_json != row["ports_bound_json"]
                        or c_state.started_at != row["container_started_at"]
                    ):
                        self.db.update_pod(
                            pid,
                            ports_bound_json=ports_json,
                            container_started_at=c_state.started_at,
                        )
                continue

            # EXITED or ERROR: guarantee no leaked GPU reservations or stale RUNNING processes
            if status in (PodStatus.EXITED, PodStatus.ERROR):
                if c_state is None and cid is not None:
                    self.db.update_pod(pid, container_id=None)
                self.db.interrupt_running_processes(pid)
                self.db.release_gpus_for_pod(pid)

    async def _periodic_reconcile_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(self.config.reconcile_interval_seconds)
                await self.reconcile_once(is_startup=False)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Periodic reconcile error: %s", exc)

    def _event_watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                for ev in self.runtime.iter_container_events(self._stop_event):
                    if self._stop_event.is_set():
                        break
                    self._handle_container_event(ev)
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.debug("Docker event stream error (will retry): %s", exc)
                    self._stop_event.wait(3.0)

    def _handle_container_event(self, ev: ContainerEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if ev.action in ("die", "stop", "destroy", "oom", "start"):
            asyncio.run_coroutine_threadsafe(self.reconcile_once(is_startup=False), self._loop)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _row_to_pod(
        self, row: dict[str, Any], *, workspace_size_bytes: int | None = None
    ) -> PodResponse:
        pull_prog = (
            PullProgress.model_validate_json(row["pull_progress_json"])
            if row["pull_progress_json"]
            else None
        )
        ports_raw = json.loads(row["ports_bound_json"] or "[]")
        ports = [PortMapping.model_validate(p) for p in ports_raw]
        env_raw = json.loads(row["env_json"] or "{}")
        gpu_h = row["gpu_healthy"]
        return PodResponse(
            podId=row["id"],
            name=row["name"],
            image=row["image"],
            status=PodStatus(row["status"]),
            gpuCount=row["gpu_count"],
            assignedGpuIds=json.loads(row["assigned_gpu_ids_json"] or "[]"),
            gpuHealthy=(bool(gpu_h) if gpu_h is not None else None),
            gpuHealthDetail=row["gpu_health_detail"],
            containerId=row["container_id"],
            containerName=row["container_name"],
            workdir=row["workdir"],
            workspacePath=row["workspace_path"],
            workspaceSizeBytes=workspace_size_bytes,
            shmSizeMb=row["shm_size_mb"],
            memoryLimitMb=row["memory_limit_mb"],
            cpuCount=row["cpu_count"],
            keepAlive=bool(row["keep_alive"]),
            command=json.loads(row["command_json"]) if row["command_json"] else None,
            env=redact_env(env_raw),
            ports=ports,
            pullProgress=pull_prog,
            warnings=json.loads(row["warnings_json"] or "[]"),
            error=row["error"],
            exitCode=row["exit_code"],
            requestKey=row["request_key"],
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
            startedAt=row["started_at"],
            stoppedAt=row["stopped_at"],
        )

    def _row_to_process(
        self,
        row: dict[str, Any],
        *,
        output_tail: str | None = None,
        output_truncated: bool = False,
        signal_sent: str | None = None,
    ) -> ProcessResponse:
        return ProcessResponse(
            processId=row["id"],
            podId=row["pod_id"],
            name=row["name"],
            command=json.loads(row["command_json"]),
            workdir=row["workdir"],
            status=ProcessStatus(row["status"]),
            pid=row["pid"],
            exitCode=row["exit_code"],
            outputTail=output_tail,
            outputTruncated=output_truncated,
            startedAt=row["started_at"],
            finishedAt=row["finished_at"],
            updatedAt=row["updated_at"],
            signalSent=signal_sent,
        )
