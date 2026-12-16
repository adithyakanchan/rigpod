"""Local serverless GPU subsystem: endpoints, autoscaler, preemption, HTTP & SDK workers."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets as py_secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from rigpod.config import RigpodConfig
from rigpod.crypto import SecretBox
from rigpod.db import StateDB, image_registry_host, utc_now_iso
from rigpod.errors import (
    ConflictError,
    InsufficientResourcesError,
    RigpodError,
    ValidationError,
)
from rigpod.gpu import GpuProvider
from rigpod.models import (
    AttemptStatus,
    CancelJobResponse,
    CreateEndpointRequest,
    EndpointHealthSummary,
    EndpointResponse,
    EndpointStatus,
    EndpointWorkerSummary,
    JobResponse,
    JobStatus,
    JobStreamChunk,
    PurgeQueueResponse,
    RunJobRequest,
    UpdateEndpointRequest,
    VolumeMountSpec,
    WorkerMode,
    WorkerStatus,
    redact_env,
)
from rigpod.runtime.base import ContainerRuntime, VolumeBind, WorkerContainerSpec
from rigpod.validation import InputError

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_STARTUP_FAILURES = 3
BACKOFF_SCHEDULE_SECONDS = (10, 30, 60)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _sanitize_text(val: str | None, max_len: int = 1024) -> str | None:
    if val is None:
        return None
    cleaned = "".join(ch if (ch >= " " or ch in "\n\t") else " " for ch in str(val))
    return cleaned[:max_len]


def resolve_secret_names(
    *, requested: list[str] | None, inherited: list[str], image_changed: bool
) -> list[str]:
    """Pick the secrets a workload receives: an explicit list, even an empty one, always wins.

    A different image may come from a different publisher, so it never receives inherited secrets
    unless the caller names them.
    """
    if requested is not None:
        return requested
    if inherited and image_changed:
        raise ConflictError(
            f"The new image would receive the secrets {inherited}. Pass `secretNames` with the ones "
            "it may have, or an empty list for none.",
            details={"requiresSecretNames": True, "inheritedSecretNames": inherited},
        )
    return inherited


class ServerlessManager:
    """Manages endpoints, worker autoscaling, preemption, HTTP dispatch, and SDK callback coordination."""

    def __init__(
        self,
        *,
        config: RigpodConfig,
        db: StateDB,
        runtime: ContainerRuntime,
        gpu_provider: GpuProvider,
        secret_box: SecretBox,
        on_gpu_freed: Callable[[], Awaitable[None]] | None = None,
        start_callback_server: bool = True,
        gpu_alloc_lock: asyncio.Lock | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.runtime = runtime
        self.gpu_provider = gpu_provider
        self.secret_box = secret_box
        self._on_gpu_freed = on_gpu_freed
        self._start_callback_server_enabled = start_callback_server
        self._gpu_alloc_lock = gpu_alloc_lock or asyncio.Lock()

        # In-memory coordination (heartbeats stay off SQLite hot path!)
        self._heartbeats: dict[str, float] = {}  # worker_id -> monotonic timestamp
        self._heartbeat_iso: dict[str, str] = {}
        self._endpoint_job_events: dict[str, asyncio.Event] = {}
        self._worker_stop_events: dict[str, asyncio.Event] = {}
        self._job_done_events: dict[str, asyncio.Event] = {}
        self._image_pull_locks: dict[str, asyncio.Lock] = {}
        self._autoscale_lock = asyncio.Lock()
        self._worker_tasks: dict[str, asyncio.Task[None]] = {}
        self._stopping_workers: set[str] = set()
        self._foreign_containers: set[str] = set()  # already reported; retried every few seconds
        self._autoscale_task: asyncio.Task[None] | None = None
        self._shutdown_event = asyncio.Event()

        # Callback bridge server state (lazily started for SDK endpoints)
        self._callback_server: Any = None
        self._callback_gateway_ip: str | None = None
        self._bridge_verified: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._shutdown_event.clear()
        await self.recycle_all_workers_on_startup()
        self._autoscale_task = asyncio.create_task(self._autoscale_loop())

    async def stop(self) -> None:
        self._shutdown_event.set()
        self._wake_all_long_polls()
        if self._autoscale_task is not None:
            self._autoscale_task.cancel()
            try:
                await self._autoscale_task
            except asyncio.CancelledError:
                pass
            self._autoscale_task = None
        for task in list(self._worker_tasks.values()):
            task.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks.values(), return_exceptions=True)
        self._worker_tasks.clear()
        if self._callback_server is not None:
            await self._callback_server.stop()
            self._callback_server = None
            self._bridge_verified = False

    def _wake_all_long_polls(self) -> None:
        for ev in self._endpoint_job_events.values():
            ev.set()
        for ev in self._worker_stop_events.values():
            ev.set()
        for ev in self._job_done_events.values():
            ev.set()

    def _get_endpoint_event(self, endpoint_id: str) -> asyncio.Event:
        ev = self._endpoint_job_events.get(endpoint_id)
        if ev is None:
            ev = asyncio.Event()
            self._endpoint_job_events[endpoint_id] = ev
        return ev

    def _get_worker_stop_event(self, worker_id: str) -> asyncio.Event:
        ev = self._worker_stop_events.get(worker_id)
        if ev is None:
            ev = asyncio.Event()
            self._worker_stop_events[worker_id] = ev
        return ev

    def notify_endpoint_job(self, endpoint_id: str) -> None:
        self._get_endpoint_event(endpoint_id).set()

    def notify_worker_stop(self, worker_id: str) -> None:
        self._get_worker_stop_event(worker_id).set()

    def notify_job_done(self, job_id: str) -> None:
        ev = self._job_done_events.get(job_id)
        if ev is not None:
            ev.set()

    async def recycle_all_workers_on_startup(self) -> None:
        """Deterministic recycle-on-restart: remove this instance's worker containers before admitting work."""
        try:
            managed = await asyncio.to_thread(self.runtime.list_managed_containers)
        except Exception as exc:
            logger.warning("Serverless startup cleanup could not list Docker containers: %s", exc)
            return

        # 1. Remove this instance's workers. The list covers the whole Docker daemon, so skip
        #    containers of other instances and any whose owner is unknown.
        for cstate in managed:
            wid = cstate.worker_id
            if not wid or cstate.instance_id != self.config.instance_id:
                continue
            try:
                await asyncio.to_thread(self.runtime.remove_container, cstate.container_id, True)
            except Exception as exc:
                logger.warning("Failed removing orphaned worker container %s: %s", wid, exc)

        # 2. Reconcile DB worker rows, abandon active attempts, and release GPUs only if container is confirmed gone
        for wrow in self.db.list_workers(live_only=True):
            wid = wrow["id"]
            cid = wrow["container_id"]
            still_present = bool(cid) and not await self._remove_worker_container(wid, cid)

            self.db.abandon_worker_attempts_and_requeue_or_fail(
                wid, error_reason="Worker recycled on service restart"
            )
            if not still_present:
                self.db.release_gpus_for_worker(wid)
                self.db.update_worker(
                    wid,
                    status=WorkerStatus.STOPPED.value,
                    token_hash="",
                    stopped_at=utc_now_iso(),
                    error=wrow["error"] or "Recycled on service restart",
                )
            else:
                self.db.update_worker(
                    wid,
                    status=WorkerStatus.UNCERTAIN.value,
                    error="Could not confirm worker container removal on restart",
                )

        self.db.sweep_orphan_reservations()

    # ------------------------------------------------------------------
    # Bridge network & callback server management
    # ------------------------------------------------------------------

    async def ensure_bridge_network(self) -> tuple[str, bool]:
        gw, recreated = await asyncio.to_thread(
            self.runtime.ensure_serverless_network,
            network_name=self.config.serverless_network_name,
            bridge_name=self.config.serverless_bridge_name,
            subnet=self.config.serverless_subnet,
            gateway=self.config.serverless_gateway,
        )
        self._callback_gateway_ip = gw
        return gw, recreated

    async def ensure_sdk_callback_ready(self) -> tuple[str, int]:
        """Ensure the managed bridge network and callback ASGI server are running & reachable."""
        gw, recreated = await self.ensure_bridge_network()
        port = self.config.serverless_callback_port
        if not self._start_callback_server_enabled:
            if recreated:
                self._bridge_verified = False
            return gw, port

        if recreated and self._callback_server is not None:
            # Bridge interface was recreated (e.g. after `docker network prune`) -> rebind & re-verify!
            logger.info("Serverless bridge was recreated; rebinding callback server on %s:%s", gw, port)
            await self._callback_server.stop()
            self._callback_server = None
            self._bridge_verified = False

        if self._callback_server is None:
            from rigpod.worker_callback import WorkerCallbackServer

            srv = WorkerCallbackServer(
                serverless=self,
                host=gw,
                port=port,
                max_payload_bytes=self.config.serverless_max_payload_bytes,
            )
            await srv.start()
            self._callback_server = srv

        if not self._bridge_verified:
            ok, detail = await asyncio.to_thread(
                self.runtime.check_bridge_reachability,
                network_name=self.config.serverless_network_name,
                gateway_ip=gw,
                port=port,
            )
            if not ok:
                raise RigpodError(
                    detail,
                    status_code=503,
                    code="bridge_unreachable",
                )
            self._bridge_verified = True
        return gw, port

    # ------------------------------------------------------------------
    # Endpoint CRUD
    # ------------------------------------------------------------------

    def _validate_registry_match(self, registry_id: str | None, image: str) -> str | None:
        if not registry_id:
            return None
        reg = self.db.get_registry(registry_id)
        img_host = image_registry_host(image)
        if reg["server"].lower() != img_host.lower():
            raise ValidationError(
                f"Registry {reg['name']!r} is configured for {reg['server']!r}, "
                f"which does not match image registry {img_host!r}."
            )
        return str(reg["id"])

    def _resolve_volumes(self, volumes: list[VolumeMountSpec]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for v in volumes:
            vol_row = self.db.get_volume(v.volumeId)
            if v.mountPath in seen:
                raise ValidationError(f"Duplicate volume mountPath: {v.mountPath!r}")
            seen.add(v.mountPath)
            out.append(
                {
                    "volumeId": vol_row["id"],
                    "mountPath": v.mountPath,
                    "readOnly": v.readOnly,
                }
            )
        return out

    def _validate_secrets(self, secret_names: list[str]) -> list[str]:
        deduped: list[str] = []
        for s in secret_names:
            self.db.get_secret(s)
            if s not in deduped:
                deduped.append(s)
        return deduped

    async def create_endpoint(self, req: CreateEndpointRequest) -> EndpointResponse:
        tmpl = self.db.get_template(req.templateId) if req.templateId else None
        image = req.image or (tmpl["image"] if tmpl else None)
        if not image:
            raise ValidationError("Either `image` or a valid `templateId` is required")

        gpu_count = (
            req.gpuCount
            if req.gpuCount is not None
            else (int(tmpl["gpu_count"]) if tmpl else 1)
        )
        gpu_shared = (
            req.gpuShared
            if req.gpuShared is not None
            else (bool(tmpl["gpu_shared"]) if tmpl else False)
        )
        command = (
            req.command
            if req.command is not None
            else (json.loads(tmpl["command_json"]) if tmpl and tmpl["command_json"] else None)
        )
        # Preserve image WORKDIR by default (only set if explicitly provided on endpoint!)
        workdir = req.workdir

        merged_env: dict[str, str] = {}
        if tmpl and tmpl["env_json"]:
            merged_env.update(self.secret_box.unseal_env(tmpl["env_json"]))
        if req.env:
            merged_env.update(req.env)
        # Re-validate merged env against reserved worker keys
        from rigpod.models import _validate_worker_env_dict

        try:
            _validate_worker_env_dict(merged_env)
        except InputError as exc:
            raise ValidationError(str(exc)) from None

        secret_names = self._validate_secrets(
            resolve_secret_names(
                requested=req.secretNames,
                inherited=json.loads(tmpl["secret_names_json"] or "[]") if tmpl else [],
                image_changed=bool(tmpl) and image != tmpl["image"],
            )
        )

        registry_id = self._validate_registry_match(
            req.registryId or (tmpl["registry_id"] if tmpl else None), image
        )
        volumes_resolved = self._resolve_volumes(req.volumes or [])

        mem_total_mb, _ = await asyncio.to_thread(self.gpu_provider.host_memory_mb)
        default_shm = max(64, min(self.config.default_shm_mb, mem_total_mb // 2))
        shm_size_mb = req.shmSizeMb if req.shmSizeMb is not None else default_shm
        memory_limit_mb = (
            req.memoryLimitMb
            if req.memoryLimitMb is not None
            else (
                self.config.default_memory_limit_mb
                if self.config.default_memory_limit_mb is not None
                else max(256, int(mem_total_mb * 0.90))
            )
        )

        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        if gpu_count > len(raw_gpus):
            raise InsufficientResourcesError(
                f"Endpoint requests {gpu_count} GPU(s) per worker, but host only has {len(raw_gpus)} GPU(s)."
            )

        warnings: list[str] = []
        if gpu_count > 0 and req.minWorkers > 0 and not gpu_shared and (req.minWorkers * gpu_count) >= len(raw_gpus):
            warnings.append(
                f"minWorkers={req.minWorkers} with gpuCount={gpu_count} (exclusive) will permanently pin all {len(raw_gpus)} host GPU(s) and block other pods/endpoints."
            )

        endpoint_id = f"ep-{uuid.uuid4().hex[:10]}"
        row = self.db.create_endpoint(
            id=endpoint_id,
            name=req.name,
            description=req.description,
            status=EndpointStatus.ACTIVE.value,
            config_version=1,
            image=image,
            worker_mode=req.workerMode.value,
            gpu_count=gpu_count,
            gpu_shared=1 if gpu_shared else 0,
            command_json=json.dumps(command) if command is not None else None,
            workdir=workdir,
            env_json=self.secret_box.seal_env(merged_env),
            secret_names_json=json.dumps(secret_names),
            volumes_json=json.dumps(volumes_resolved),
            registry_id=registry_id,
            shm_size_mb=shm_size_mb,
            memory_limit_mb=memory_limit_mb,
            cpu_count=req.cpuCount,
            no_new_privileges=1 if req.noNewPrivileges else 0,
            http_port=req.httpPort,
            http_health_path=req.httpHealthPath,
            http_invoke_path=req.httpInvokePath,
            http_envelope=req.httpEnvelope,
            min_workers=req.minWorkers,
            max_workers=req.maxWorkers,
            idle_timeout_seconds=req.idleTimeoutSeconds,
            startup_timeout_seconds=req.startupTimeoutSeconds,
            execution_timeout_seconds=req.executionTimeoutSeconds,
            queue_ttl_seconds=req.queueTtlSeconds,
            result_ttl_seconds=req.resultTtlSeconds,
            max_retries=req.maxRetries,
            ping_interval_ms=req.pingIntervalMs,
            warnings_json=json.dumps(warnings),
        )
        if req.minWorkers > 0:
            asyncio.create_task(self.autoscale_once())
        return self._row_to_endpoint(row)

    async def list_endpoints(self) -> list[EndpointResponse]:
        return [self._row_to_endpoint(r) for r in self.db.list_endpoints()]

    async def get_endpoint(self, identifier: str) -> EndpointResponse:
        return self._row_to_endpoint(self.db.get_endpoint(identifier))

    async def update_endpoint(
        self, identifier: str, req: UpdateEndpointRequest
    ) -> EndpointResponse:
        row = self.db.get_endpoint(identifier)
        eid = row["id"]
        if row["status"] == EndpointStatus.DELETING.value:
            raise ConflictError(f"Endpoint {eid!r} is being deleted")

        resolve_secret_names(
            requested=req.secretNames,
            inherited=json.loads(row["secret_names_json"] or "[]"),
            image_changed=req.image is not None and req.image != row["image"],
        )

        updates: dict[str, Any] = {}
        bump_version = False

        if req.name is not None:
            updates["name"] = req.name
        if req.description is not None:
            updates["description"] = req.description
        if req.image is not None and req.image != row["image"]:
            updates["image"] = req.image
            bump_version = True
        if req.workerMode is not None and req.workerMode.value != row["worker_mode"]:
            updates["worker_mode"] = req.workerMode.value
            bump_version = True
        if req.gpuCount is not None and req.gpuCount != row["gpu_count"]:
            updates["gpu_count"] = req.gpuCount
            bump_version = True
        if req.gpuShared is not None and bool(req.gpuShared) != bool(row["gpu_shared"]):
            updates["gpu_shared"] = 1 if req.gpuShared else 0
            bump_version = True
        if req.command is not None:
            updates["command_json"] = json.dumps(req.command)
            bump_version = True
        if req.workdir is not None:
            updates["workdir"] = req.workdir
            bump_version = True
        if req.env is not None:
            updates["env_json"] = self.secret_box.seal_env(req.env)
            bump_version = True
        if req.secretNames is not None:
            updates["secret_names_json"] = json.dumps(self._validate_secrets(req.secretNames))
            bump_version = True
        if req.volumes is not None:
            updates["volumes_json"] = json.dumps(self._resolve_volumes(req.volumes))
            bump_version = True
        if req.registryId is not None:
            eff_img = updates.get("image") or row["image"]
            updates["registry_id"] = self._validate_registry_match(req.registryId or None, eff_img)
            bump_version = True
        if req.shmSizeMb is not None:
            updates["shm_size_mb"] = req.shmSizeMb
            bump_version = True
        if req.memoryLimitMb is not None:
            updates["memory_limit_mb"] = req.memoryLimitMb
            bump_version = True
        if req.cpuCount is not None:
            updates["cpu_count"] = req.cpuCount
            bump_version = True
        if req.noNewPrivileges is not None:
            updates["no_new_privileges"] = 1 if req.noNewPrivileges else 0
            bump_version = True
        if req.httpPort is not None:
            updates["http_port"] = req.httpPort
            bump_version = True
        if req.httpHealthPath is not None:
            updates["http_health_path"] = req.httpHealthPath
            bump_version = True
        if req.httpInvokePath is not None:
            updates["http_invoke_path"] = req.httpInvokePath
            bump_version = True
        if req.httpEnvelope is not None:
            updates["http_envelope"] = req.httpEnvelope
            bump_version = True
        if req.pingIntervalMs is not None:
            updates["ping_interval_ms"] = req.pingIntervalMs
            bump_version = True

        new_min = req.minWorkers if req.minWorkers is not None else int(row["min_workers"])
        new_max = req.maxWorkers if req.maxWorkers is not None else int(row["max_workers"])
        if new_min > new_max:
            raise ValidationError(f"minWorkers ({new_min}) cannot exceed maxWorkers ({new_max})")
        if req.minWorkers is not None:
            updates["min_workers"] = req.minWorkers
        if req.maxWorkers is not None:
            updates["max_workers"] = req.maxWorkers
        if req.idleTimeoutSeconds is not None:
            updates["idle_timeout_seconds"] = req.idleTimeoutSeconds
        if req.startupTimeoutSeconds is not None:
            updates["startup_timeout_seconds"] = req.startupTimeoutSeconds
        if req.executionTimeoutSeconds is not None:
            updates["execution_timeout_seconds"] = req.executionTimeoutSeconds
        if req.queueTtlSeconds is not None:
            updates["queue_ttl_seconds"] = req.queueTtlSeconds
        if req.resultTtlSeconds is not None:
            updates["result_ttl_seconds"] = req.resultTtlSeconds
        if req.maxRetries is not None:
            updates["max_retries"] = req.maxRetries

        if bump_version:
            updates["config_version"] = int(row["config_version"]) + 1
        if bump_version or req.resetHealth:
            updates["status"] = EndpointStatus.ACTIVE.value
            updates["consecutive_failures"] = 0
            updates["backoff_until"] = None
            updates["last_error"] = None

        updated = self.db.update_endpoint(eid, **updates)

        if bump_version:
            # Drain existing workers so they stop taking new work and recycle cleanly
            for w in self.db.list_workers(eid, live_only=True):
                if w["status"] in (WorkerStatus.IDLE.value, WorkerStatus.RUNNING.value, WorkerStatus.INITIALIZING.value):
                    self.db.update_worker(w["id"], status=WorkerStatus.DRAINING.value)
                    self.notify_endpoint_job(eid)
        asyncio.create_task(self.autoscale_once())
        return self._row_to_endpoint(updated)

    async def delete_endpoint(self, identifier: str) -> dict[str, Any]:
        row = self.db.get_endpoint(identifier)
        eid = row["id"]
        self.db.update_endpoint(eid, status=EndpointStatus.DELETING.value)
        purged = self.db.purge_endpoint_queue(eid)

        live_workers = self.db.list_workers(eid, live_only=True)
        for w in live_workers:
            self.db.update_worker(w["id"], status=WorkerStatus.DRAINING.value)
            self.notify_worker_stop(w["id"])
        self.notify_endpoint_job(eid)

        stopped_workers = 0
        for w in live_workers:
            await self._stop_and_remove_worker(w["id"], reason="Endpoint deleted")
            stopped_workers += 1

        self.db.delete_endpoint_record(eid)
        if self._on_gpu_freed:
            await self._on_gpu_freed()
        return {
            "endpointId": eid,
            "name": row["name"],
            "deleted": True,
            "stoppedWorkers": stopped_workers,
            "purgedQueuedJobs": len(purged),
        }

    # ------------------------------------------------------------------
    # Jobs API
    # ------------------------------------------------------------------

    async def run_job(self, endpoint_identifier: str, req: RunJobRequest) -> JobResponse:
        ep = self.db.get_endpoint(endpoint_identifier)
        eid = ep["id"]
        if ep["status"] == EndpointStatus.DELETING.value:
            raise ConflictError(f"Endpoint {ep['name']!r} is being deleted")
        if ep["status"] == EndpointStatus.UNHEALTHY.value:
            raise ConflictError(
                f"Endpoint {ep['name']!r} is UNHEALTHY ({ep['last_error'] or 'repeated startup failures'}). "
                f"Fix the configuration and call update-endpoint with resetHealth=true."
            )

        input_json = json.dumps(req.input, ensure_ascii=False)
        if len(input_json.encode("utf-8")) > self.config.serverless_max_payload_bytes:
            raise ValidationError(
                f"Job input exceeds maximum size ({self.config.serverless_max_payload_bytes} bytes)"
            )

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        exec_timeout = req.executionTimeoutSeconds or int(ep["execution_timeout_seconds"])
        fingerprint = (
            self.secret_box.fingerprint(
                # The inner hash keeps fingerprints from older versions comparable.
                hashlib.sha256(
                    json.dumps(
                        {"input": req.input, "executionTimeoutSeconds": exec_timeout},
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
            )
            if req.requestKey is not None
            else None
        )

        row, is_new = self.db.create_job(
            job_id=job_id,
            endpoint_id=eid,
            input_json=input_json,
            max_retries=int(ep["max_retries"]),
            execution_timeout_seconds=exec_timeout,
            queue_ttl_seconds=int(ep["queue_ttl_seconds"]),
            max_queued_jobs=self.config.serverless_max_queued_jobs_per_endpoint,
            request_key=req.requestKey,
            request_fingerprint=fingerprint,
        )
        if is_new:
            self.notify_endpoint_job(eid)
            asyncio.create_task(self.autoscale_once())

        if req.waitSeconds and req.waitSeconds > 0:
            ev = self._job_done_events.setdefault(row["id"], asyncio.Event())
            try:
                deadline = time.monotonic() + min(req.waitSeconds, 45)
                while time.monotonic() < deadline:
                    cur = self.db.get_job(eid, row["id"])
                    if cur["status"] not in (JobStatus.IN_QUEUE.value, JobStatus.IN_PROGRESS.value):
                        row = cur
                        break
                    rem = max(0.05, min(1.0, deadline - time.monotonic()))
                    ev.clear()
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=rem)
                    except TimeoutError:
                        pass
                row = self.db.get_job(eid, row["id"])
            finally:
                self._job_done_events.pop(row["id"], None)

        return self._row_to_job(row)

    async def get_job(
        self,
        endpoint_identifier: str,
        job_id: str,
        *,
        since_seq: int | None = None,
        max_output_chars: int | None = None,
    ) -> JobResponse:
        ep = self.db.get_endpoint(endpoint_identifier)
        row = self.db.get_job(ep["id"], job_id)
        chunks = None
        next_seq = None
        if since_seq is not None:
            raw_chunks = self.db.list_stream_chunks(job_id, since_seq=since_seq)
            chunks = [
                JobStreamChunk(
                    seq=int(c["seq"]),
                    output=json.loads(c["payload_json"]),
                    createdAt=c["created_at"],
                )
                for c in raw_chunks
            ]
            next_seq = chunks[-1].seq if chunks else since_seq
        return self._row_to_job(
            row,
            stream_chunks=chunks,
            next_since_seq=next_seq,
            max_output_chars=max_output_chars,
        )

    async def list_jobs(
        self,
        endpoint_identifier: str,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[JobResponse]:
        ep = self.db.get_endpoint(endpoint_identifier)
        rows = self.db.list_jobs(ep["id"], status=status, limit=min(max(1, limit), 200))
        return [self._row_to_job(r, include_payloads=False) for r in rows]

    async def cancel_job(self, endpoint_identifier: str, job_id: str) -> CancelJobResponse:
        ep = self.db.get_endpoint(endpoint_identifier)
        updated, worker_id = self.db.cancel_job(
            ep["id"], job_id, reason="Cancelled by caller", timed_out=False
        )
        if worker_id:
            self.notify_worker_stop(worker_id)
            # For HTTP workers, abort the active task & recycle worker cleanly
            if ep["worker_mode"] == WorkerMode.HTTP.value:
                asyncio.create_task(
                    self._recycle_http_worker_for_cancel(worker_id, "Job cancelled")
                )
        self.notify_job_done(job_id)
        was_cancelled = updated["status"] == JobStatus.CANCELLED.value
        note = (
            "Stop signal queued for active worker"
            if worker_id
            else ("Job cancelled before execution" if was_cancelled else f"Job already {updated['status']}")
        )
        return CancelJobResponse(
            jobId=job_id,
            endpointId=ep["id"],
            status=JobStatus(updated["status"]),
            cancelled=was_cancelled,
            note=note,
        )

    async def purge_endpoint_queue(self, endpoint_identifier: str) -> PurgeQueueResponse:
        ep = self.db.get_endpoint(endpoint_identifier)
        ids = self.db.purge_endpoint_queue(ep["id"])
        for jid in ids:
            self.notify_job_done(jid)
        return PurgeQueueResponse(
            endpointId=ep["id"],
            purgedJobCount=len(ids),
            purgedJobIds=ids,
        )

    # ------------------------------------------------------------------
    # Unified Preemption (callable by RigpodService for pods AND by autoscaler!)
    # ------------------------------------------------------------------

    async def preempt_idle_workers_if_needed(
        self,
        *,
        needed_gpu_count: int,
        gpu_shared: bool,
        available_gpu_uuids: list[str],
        requested_gpu_ids: list[str] | None = None,
        exclude_endpoint_id: str | None = None,
    ) -> int:
        """Atomically mark idle preemptible workers DRAINING, stop/remove them, and confirm GPU release."""
        if needed_gpu_count <= 0:
            return 0
        to_evict = self.db.mark_idle_workers_for_preemption(
            needed_gpu_count=needed_gpu_count,
            gpu_shared=gpu_shared,
            available_gpu_uuids=available_gpu_uuids,
            requested_gpu_ids=requested_gpu_ids,
            exclude_endpoint_id=exclude_endpoint_id,
        )
        if not to_evict:
            return 0
        evicted_count = 0
        for wrow in to_evict:
            self.notify_endpoint_job(wrow["endpoint_id"])
            self.notify_worker_stop(wrow["id"])
            stopped = await self._stop_and_remove_worker(
                wrow["id"], reason="Preempted to free GPU capacity"
            )
            if stopped:
                evicted_count += 1
        return evicted_count

    def should_worker_yield_to_older_waiter(
        self, endpoint_id: str, worker_row: dict[str, Any]
    ) -> bool:
        """Anti-starvation check: yield after min_residency_seconds if an older waiter needs the GPU."""
        if int(worker_row.get("gpu_shared", 0)) == 1:
            return False
        gpus = json.loads(worker_row.get("assigned_gpu_ids_json") or "[]")
        if not gpus:
            return False
        oldest = self.db.get_oldest_waiter()
        if oldest is None:
            return False
        wtype, wid, _ts = oldest
        if wtype == "endpoint" and wid == endpoint_id:
            return False
        # Respect short minimum residency to avoid model-swap thrash
        ready_dt = _parse_iso(worker_row.get("ready_at") or worker_row.get("started_at"))
        if ready_dt is not None:
            age = (datetime.now(UTC) - ready_dt).total_seconds()
            if age < self.config.serverless_min_residency_seconds:
                return False
        return True

    # ------------------------------------------------------------------
    # Autoscaler Loop
    # ------------------------------------------------------------------

    async def _autoscale_loop(self) -> None:
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.serverless_autoscale_interval_seconds)
                await self.autoscale_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Serverless autoscale tick error: %s", exc)

    async def autoscale_once(self) -> None:
        async with self._autoscale_lock:
            if self._shutdown_event.is_set():
                return
            now = datetime.now(UTC)
            self.db.expire_and_prune_jobs_and_workers()

            endpoints = self.db.list_endpoints()
            ep_by_id = {e["id"]: e for e in endpoints}

            # 1. Monitor live workers: timeouts, dead containers, stale heartbeats, unacked leases, idle scale-down
            await self._reconcile_workers(ep_by_id, now)

            # 2. Scale up endpoints with demand or below min_workers (respecting FIFO waiter order!)
            raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
            available_uuids = [g.uuid for g in raw_gpus]
            oldest_waiter = self.db.get_oldest_waiter()

            # Build priority-ordered list of endpoints needing workers
            candidates: list[tuple[str, dict[str, Any]]] = []
            for ep in endpoints:
                if ep["status"] != EndpointStatus.ACTIVE.value:
                    continue
                backoff = _parse_iso(ep.get("backoff_until"))
                if backoff is not None and now < backoff:
                    continue
                counts = self.db.get_endpoint_job_counts(ep["id"])
                queued = counts.get(JobStatus.IN_QUEUE.value, 0)
                in_prog = counts.get(JobStatus.IN_PROGRESS.value, 0)
                desired = min(
                    int(ep["max_workers"]),
                    max(int(ep["min_workers"]), queued + in_prog),
                )
                live = [
                    w
                    for w in self.db.list_workers(ep["id"], live_only=True)
                    if w["status"] not in (WorkerStatus.DRAINING.value, WorkerStatus.UNCERTAIN.value)
                ]
                if len(live) < desired:
                    oldest_job = self.db.list_jobs(ep["id"], status=JobStatus.IN_QUEUE.value, limit=1)
                    sort_key = oldest_job[0]["created_at"] if oldest_job else ep["created_at"]
                    candidates.append((sort_key, ep))

            candidates.sort(key=lambda x: x[0])
            total_live = len(self.db.list_workers(live_only=True))

            for _ts, ep in candidates:
                if total_live >= self.config.serverless_max_total_workers:
                    break
                # Respect FIFO: if a queued pod is strictly older than this endpoint's demand, let pod drain first!
                if (
                    int(ep["gpu_count"]) > 0
                    and int(ep["min_workers"]) == 0
                    and oldest_waiter is not None
                    and oldest_waiter[0] == "pod"
                ):
                    if self._on_gpu_freed:
                        await self._on_gpu_freed()
                    continue

                started = await self._try_spawn_worker(ep, available_uuids)
                if started:
                    total_live += 1

    async def _reconcile_workers(
        self, ep_by_id: dict[str, dict[str, Any]], now: datetime
    ) -> None:
        live_workers = self.db.list_workers(live_only=True)
        live_worker_ids = {w["id"] for w in live_workers}

        # Check managed Docker containers once (also sweeps orphaned worker containers!)
        try:
            managed = await asyncio.to_thread(self.runtime.list_managed_containers)
            by_cid = {c.container_id: c for c in managed}
            for c in managed:
                if (
                    c.worker_id
                    and c.instance_id == self.config.instance_id
                    and c.worker_id not in live_worker_ids
                    and c.worker_id not in self._stopping_workers
                    and c.worker_id not in self._worker_tasks
                ):
                    logger.warning(
                        "Sweeping orphaned serverless worker container %s (%s)",
                        c.worker_id,
                        c.container_id,
                    )
                    try:
                        await asyncio.to_thread(self.runtime.remove_container, c.container_id, True)
                    except Exception as exc:
                        logger.warning("Failed removing orphan worker %s: %s", c.container_id, exc)
        except Exception:
            by_cid = None  # Docker unreachable -> NEVER release GPUs!

        if not live_workers:
            return

        # Group live count per endpoint for min_workers protection
        live_by_ep: dict[str, int] = {}
        for w in live_workers:
            if w["status"] not in (WorkerStatus.DRAINING.value, WorkerStatus.UNCERTAIN.value):
                live_by_ep[w["endpoint_id"]] = live_by_ep.get(w["endpoint_id"], 0) + 1

        for w in live_workers:
            wid = w["id"]
            eid = w["endpoint_id"]
            ep = ep_by_id.get(eid)
            if ep is None or wid in self._stopping_workers:
                continue

            status = WorkerStatus(w["status"])
            cid = w["container_id"]
            active_attempts = self.db.list_active_attempts_for_worker(wid)

            # A. UNCERTAIN worker retry cleanup
            if status == WorkerStatus.UNCERTAIN:
                await self._stop_and_remove_worker(wid, reason="Reconciling uncertain worker")
                continue

            # B. Check Docker container liveness (if container created)
            if cid and by_cid is not None:
                cstate = by_cid.get(cid)
                if cstate is None or not cstate.running:
                    log_tail = ""
                    if cstate is not None:
                        try:
                            lr = await asyncio.to_thread(
                                self.runtime.get_container_logs, cid, tail=30, max_bytes=4096
                            )
                            log_tail = lr.logs.strip()
                        except Exception:
                            pass
                    was_startup = status in (WorkerStatus.PROVISIONING, WorkerStatus.INITIALIZING)
                    reason = (
                        f"Worker container exited unexpectedly (code={cstate.exit_code if cstate else 'missing'})"
                        + (f": {log_tail[-300:]}" if log_tail else "")
                    )
                    if status != WorkerStatus.DRAINING and was_startup:
                        self._record_endpoint_startup_failure(eid, reason)
                    await self._stop_and_remove_worker(wid, reason=reason)
                    continue

            # C. Startup timeout check
            if status == WorkerStatus.INITIALIZING:
                started_dt = _parse_iso(w.get("started_at") or w.get("created_at"))
                if started_dt and (now - started_dt).total_seconds() > int(ep["startup_timeout_seconds"]):
                    reason = f"Worker startup timed out after {ep['startup_timeout_seconds']}s"
                    self._record_endpoint_startup_failure(eid, reason)
                    await self._stop_and_remove_worker(wid, reason=reason)
                    continue

            # D. Heartbeat staleness (SDK mode, after ready)
            if (
                ep["worker_mode"] == WorkerMode.SDK.value
                and status in (WorkerStatus.IDLE, WorkerStatus.RUNNING)
            ):
                hb_mono = self._heartbeats.get(wid)
                hb_limit = max(45.0, 4.0 * (int(ep["ping_interval_ms"]) / 1000.0))
                if hb_mono is not None and (time.monotonic() - hb_mono) > hb_limit:
                    await self._stop_and_remove_worker(
                        wid, reason=f"Worker heartbeat lost for >{int(hb_limit)}s"
                    )
                    continue

            # E. Check active attempt execution timeouts, unacked delivery loss, & STOPPING grace deadlines
            recycle_reason: str | None = None
            ping_sec = max(1.0, int(ep["ping_interval_ms"]) / 1000.0)
            for att in active_attempts:
                if att["status"] == AttemptStatus.STOPPING.value:
                    stop_dt = _parse_iso(att.get("stop_requested_at"))
                    if stop_dt and (now - stop_dt).total_seconds() >= self.config.serverless_cancel_grace_seconds:
                        recycle_reason = (
                            f"Worker did not clear stopped job within {self.config.serverless_cancel_grace_seconds}s grace"
                        )
                        break
                elif att["status"] == AttemptStatus.LEASED.value:
                    job = self.db.get_job_by_id(att["job_id"])
                    if job is None:
                        continue
                    claimed_dt = _parse_iso(att.get("claimed_at"))
                    # Unacked delivery timeout (SDK mode only: lost in poll disconnect)
                    if (
                        ep["worker_mode"] == WorkerMode.SDK.value
                        and att["ack_at"] is None
                        and claimed_dt is not None
                        and (now - claimed_dt).total_seconds() >= max(30.0, 3.0 * ping_sec)
                    ):
                        self.db.abandon_worker_attempts_and_requeue_or_fail(
                            wid,
                            error_reason="Unacknowledged job delivery timeout",
                            requeue_unacked_free=True,
                        )
                        self.notify_endpoint_job(eid)
                        continue
                    # Execution timeout
                    if (
                        claimed_dt is not None
                        and (now - claimed_dt).total_seconds() >= int(job["execution_timeout_seconds"])
                    ):
                        _, sig_wid = self.db.cancel_job(
                            eid,
                            job["id"],
                            reason=f"Execution timed out after {job['execution_timeout_seconds']}s",
                            timed_out=True,
                        )
                        self.notify_job_done(job["id"])
                        if sig_wid:
                            self.notify_worker_stop(sig_wid)
                            if ep["worker_mode"] == WorkerMode.HTTP.value:
                                recycle_reason = f"HTTP job {job['id']} timed out"
                                break

            if recycle_reason:
                await self._stop_and_remove_worker(wid, reason=recycle_reason)
                continue

            # F. DRAINING worker with 0 active leases -> stop & remove immediately!
            if status == WorkerStatus.DRAINING and len(active_attempts) == 0:
                await self._stop_and_remove_worker(wid, reason="Drained")
                continue

            # G. Idle scale-to-zero (above min_workers)
            if (
                status == WorkerStatus.IDLE
                and len(active_attempts) == 0
                and live_by_ep.get(eid, 0) > int(ep["min_workers"])
            ):
                idle_dt = _parse_iso(w.get("idle_since"))
                # Also drain immediately if an older waiter needs this GPU (anti-starvation!)
                yield_now = self.should_worker_yield_to_older_waiter(eid, w)
                idle_expired = (
                    idle_dt is not None
                    and (now - idle_dt).total_seconds() >= int(ep["idle_timeout_seconds"])
                )
                if yield_now or idle_expired:
                    self.db.update_worker(wid, status=WorkerStatus.DRAINING.value)
                    live_by_ep[eid] = max(0, live_by_ep.get(eid, 1) - 1)
                    self.notify_endpoint_job(eid)
                    reason = "Yielding GPU to older queued workload" if yield_now else "Idle timeout scale-to-zero"
                    await self._stop_and_remove_worker(wid, reason=reason)

    async def _try_spawn_worker(
        self, ep: dict[str, Any], available_gpu_uuids: list[str]
    ) -> bool:
        eid = ep["id"]
        image = ep["image"]
        gpu_count = int(ep["gpu_count"])
        gpu_shared = bool(ep["gpu_shared"])

        # 1. Pull image BEFORE reserving or preempting any GPU! (serialized per image)
        pull_lock = self._image_pull_locks.setdefault(image, asyncio.Lock())
        async with pull_lock:
            exists = await asyncio.to_thread(self.runtime.image_exists, image)
            if not exists:
                try:
                    auth_cfg = self._resolve_registry_auth(ep["registry_id"], image)
                    await asyncio.to_thread(self.runtime.pull_image, image, None, auth_cfg)
                except Exception as exc:
                    self._record_endpoint_startup_failure(eid, f"Image pull failed: {exc}")
                    return False

        # 2. Ensure bridge network & SDK callback server (if SDK mode) BEFORE reserving GPU!
        try:
            if ep["worker_mode"] == WorkerMode.SDK.value:
                gw_ip, cb_port = await self.ensure_sdk_callback_ready()
            else:
                gw_ip, _recreated = await self.ensure_bridge_network()
                cb_port = self.config.serverless_callback_port
        except Exception as exc:
            self._record_endpoint_startup_failure(eid, str(exc))
            return False

        # 3. Atomic preemption + GPU reservation serialized under shared `_gpu_alloc_lock`!
        worker_id = f"wrk-{uuid.uuid4().hex[:10]}"
        raw_token = py_secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)

        async with self._gpu_alloc_lock:
            wrow = self.db.create_worker_with_reservation(
                worker_id=worker_id,
                endpoint_id=eid,
                config_version=int(ep["config_version"]),
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                available_gpu_uuids=available_gpu_uuids,
                token_hash=token_hash,
            )
            if wrow is None and gpu_count > 0:
                evicted = await self.preempt_idle_workers_if_needed(
                    needed_gpu_count=gpu_count,
                    gpu_shared=gpu_shared,
                    available_gpu_uuids=available_gpu_uuids,
                    exclude_endpoint_id=eid,
                )
                if evicted > 0:
                    wrow = self.db.create_worker_with_reservation(
                        worker_id=worker_id,
                        endpoint_id=eid,
                        config_version=int(ep["config_version"]),
                        gpu_count=gpu_count,
                        gpu_shared=gpu_shared,
                        available_gpu_uuids=available_gpu_uuids,
                        token_hash=token_hash,
                    )
        if wrow is None:
            return False

        # 4. Launch container in background task (never cancelled mid-create!)
        task = asyncio.create_task(
            self._launch_and_run_worker(ep, wrow, raw_token, gw_ip, cb_port)
        )
        self._worker_tasks[worker_id] = task
        task.add_done_callback(lambda _t, w=worker_id: self._worker_tasks.pop(w, None))
        return True

    async def _launch_and_run_worker(
        self,
        ep: dict[str, Any],
        wrow: dict[str, Any],
        raw_token: str,
        gw_ip: str,
        cb_port: int,
    ) -> None:
        wid = wrow["id"]
        eid = ep["id"]
        try:
            spec = await self._build_worker_spec(ep, wrow, raw_token, gw_ip, cb_port)
            state = await asyncio.to_thread(self.runtime.create_and_start_worker_container, spec)

            # Re-check desired state after Docker create+start (endpoint may have been deleted mid-start)
            cur_ep = self.db.get_endpoint_or_none(eid)
            cur_w = self.db.get_worker(wid)
            if (
                cur_ep is None
                or cur_ep["status"] == EndpointStatus.DELETING.value
                or cur_w is None
                or cur_w["status"] == WorkerStatus.DRAINING.value
            ):
                self.db.update_worker(wid, container_id=state.container_id)
                await self._stop_and_remove_worker(wid, reason="Cancelled during startup")
                return

            self.db.update_worker(
                wid,
                status=WorkerStatus.INITIALIZING.value,
                container_id=state.container_id,
                container_ip=state.container_ip,
                started_at=state.started_at or utc_now_iso(),
            )
            self._heartbeats[wid] = time.monotonic()

            if ep["worker_mode"] == WorkerMode.SDK.value and not state.container_ip:
                raise RigpodError("SDK worker container received no bridge IP")
            if ep["worker_mode"] == WorkerMode.HTTP.value:
                await self._run_http_worker_loop(ep, wid, state.container_ip)
        except Exception as exc:
            logger.exception("Failed launching worker %s for endpoint %s: %s", wid, eid, exc)
            self._record_endpoint_startup_failure(eid, str(exc))
            await self._stop_and_remove_worker(wid, reason=str(exc))

    async def _build_worker_spec(
        self,
        ep: dict[str, Any],
        wrow: dict[str, Any],
        raw_token: str,
        gw_ip: str,
        cb_port: int,
    ) -> WorkerContainerSpec:
        wid = wrow["id"]
        eid = ep["id"]
        assigned_uuids: list[str] = json.loads(wrow["assigned_gpu_ids_json"] or "[]")
        cdi_uuids = await asyncio.to_thread(self.gpu_provider.detect_cdi_uuids)
        use_cdi = bool(assigned_uuids) and all(u in cdi_uuids for u in assigned_uuids)

        # Merge secrets -> endpoint env -> rigpod control env LAST (so control vars can't be overridden)
        env: dict[str, str] = {}
        for sec_name in json.loads(ep["secret_names_json"] or "[]"):
            sec_row = self.db.get_secret(sec_name)
            env[sec_name] = self.secret_box.decrypt(sec_row["encrypted_value"])
        env.update(self.secret_box.unseal_env(ep["env_json"]))

        # Ensure bridge gateway bypasses any proxy configuration
        no_proxy_items = [p.strip() for p in env.get("NO_PROXY", "").split(",") if p.strip()]
        for entry in ("localhost", "127.0.0.1", gw_ip):
            if entry not in no_proxy_items:
                no_proxy_items.append(entry)
        env["NO_PROXY"] = ",".join(no_proxy_items)
        env["no_proxy"] = env["NO_PROXY"]

        if ep["worker_mode"] == WorkerMode.SDK.value:
            # Default RUNPOD_MIN_DISK_PERCENT=1 unless user explicitly configured it
            env.setdefault("RUNPOD_MIN_DISK_PERCENT", "1")
            base = f"http://{gw_ip}:{cb_port}/worker/v2/{eid}"
            env["RUNPOD_POD_ID"] = wid
            env["RUNPOD_ENDPOINT_ID"] = eid
            env["RUNPOD_AI_API_KEY"] = raw_token
            env["RUNPOD_WEBHOOK_GET_JOB"] = f"{base}/job-take/$ID?v=1"
            env["RUNPOD_WEBHOOK_POST_OUTPUT"] = f"{base}/job-done/$RUNPOD_POD_ID/$ID?v=1"
            env["RUNPOD_WEBHOOK_POST_STREAM"] = f"{base}/job-stream/$RUNPOD_POD_ID/$ID?v=1"
            env["RUNPOD_WEBHOOK_PING"] = f"{base}/ping/$RUNPOD_POD_ID?v=1"
            env["RUNPOD_PING_INTERVAL"] = str(max(1000, int(ep["ping_interval_ms"])))
            env["RUNPOD_GPU_COUNT"] = str(int(ep["gpu_count"]))
            if ep["cpu_count"]:
                env["RUNPOD_CPU_COUNT"] = str(int(ep["cpu_count"]))
            if ep["memory_limit_mb"]:
                env["RUNPOD_MEM_GB"] = str(max(1, int(ep["memory_limit_mb"]) // 1024))

        shared_binds: list[VolumeBind] = []
        for v_entry in json.loads(ep["volumes_json"] or "[]"):
            vol_row = self.db.get_volume(v_entry["volumeId"])
            shared_binds.append(
                VolumeBind(
                    host_path=vol_row["host_path"],
                    container_path=v_entry["mountPath"],
                    read_only=bool(v_entry.get("readOnly", False)),
                )
            )

        return WorkerContainerSpec(
            worker_id=wid,
            endpoint_id=eid,
            container_name=f"rigpod-{wid}",
            image=ep["image"],
            gpu_uuids=assigned_uuids,
            use_cdi=use_cdi,
            network_name=self.config.serverless_network_name,
            shm_size_mb=int(ep["shm_size_mb"]),
            memory_limit_mb=ep["memory_limit_mb"],
            cpu_count=ep["cpu_count"],
            pids_limit=self.config.default_pids_limit,
            log_max_size=self.config.log_max_size,
            log_max_file=self.config.log_max_file,
            no_new_privileges=bool(ep["no_new_privileges"]),
            command=json.loads(ep["command_json"]) if ep["command_json"] else None,
            workdir=ep["workdir"],
            env=env,
            shared_volumes=shared_binds,
            instance_id=self.config.instance_id,
        )

    # ------------------------------------------------------------------
    # HTTP Mode Worker Dispatcher
    # ------------------------------------------------------------------

    async def _run_http_worker_loop(
        self, ep: dict[str, Any], worker_id: str, container_ip: str | None
    ) -> None:
        eid = ep["id"]
        if not container_ip:
            self._record_endpoint_startup_failure(eid, "HTTP worker container received no bridge IP")
            await self._stop_and_remove_worker(worker_id, reason="No container IP on bridge network")
            return

        port = int(ep["http_port"])
        health_url = f"http://{container_ip}:{port}{ep['http_health_path']}"
        invoke_url = f"http://{container_ip}:{port}{ep['http_invoke_path']}"
        max_bytes = self.config.serverless_max_payload_bytes

        # 1. Poll health endpoint until 2xx (strictly no redirects, no proxy env)
        deadline = time.monotonic() + int(ep["startup_timeout_seconds"])
        ready = False
        async with httpx.AsyncClient(
            follow_redirects=False, trust_env=False, timeout=httpx.Timeout(5.0)
        ) as health_client:
            while time.monotonic() < deadline and not self._shutdown_event.is_set():
                w = self.db.get_worker(worker_id)
                if w is None or w["status"] in (
                    WorkerStatus.DRAINING.value,
                    WorkerStatus.STOPPED.value,
                    WorkerStatus.ERROR.value,
                ):
                    return
                try:
                    resp = await health_client.get(health_url)
                    if 200 <= resp.status_code < 300:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)

        if not ready:
            reason = f"HTTP worker health check {health_url} timed out"
            self._record_endpoint_startup_failure(eid, reason)
            await self._stop_and_remove_worker(worker_id, reason=reason)
            return

        now = utc_now_iso()
        self.db.update_worker(
            worker_id, status=WorkerStatus.IDLE.value, ready_at=now, idle_since=now
        )
        self.db.update_endpoint(eid, consecutive_failures=0, backoff_until=None, last_error=None)

        # 2. Dispatch loop (single concurrency per worker in Phase 4.2)
        ep_ev = self._get_endpoint_event(eid)
        while not self._shutdown_event.is_set():
            w = self.db.get_worker(worker_id)
            if w is None or w["status"] not in (WorkerStatus.IDLE.value, WorkerStatus.RUNNING.value):
                break
            if self.should_worker_yield_to_older_waiter(eid, w):
                self.db.update_worker(worker_id, status=WorkerStatus.DRAINING.value)
                break

            claimed = self.db.claim_next_job_for_worker(
                endpoint_id=eid, worker_id=worker_id, max_concurrency=1
            )
            if claimed is None:
                ep_ev.clear()
                try:
                    await asyncio.wait_for(ep_ev.wait(), timeout=2.0)
                except TimeoutError:
                    pass
                continue

            job_row, att_row = claimed
            await self._execute_http_job(
                ep=ep,
                worker_id=worker_id,
                job_row=job_row,
                attempt_id=att_row["id"],
                invoke_url=invoke_url,
                max_bytes=max_bytes,
            )

    async def _execute_http_job(
        self,
        *,
        ep: dict[str, Any],
        worker_id: str,
        job_row: dict[str, Any],
        attempt_id: str,
        invoke_url: str,
        max_bytes: int,
    ) -> None:
        job_id = job_row["id"]
        timeout_sec = int(job_row["execution_timeout_seconds"])
        raw_input = json.loads(job_row["input_json"] or "{}")
        body = (
            {"id": job_id, "input": raw_input}
            if ep["http_envelope"] == "job"
            else raw_input
        )

        # Mark attempt acknowledged immediately since rigpod owns dispatch
        self.db.ack_attempts(worker_id, [attempt_id])
        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                timeout=httpx.Timeout(timeout_sec, connect=10.0),
            ) as client:
                async with client.stream("POST", invoke_url, json=body) as resp:
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > max_bytes:
                            self.db.complete_job_attempt(
                                attempt_id=attempt_id,
                                worker_id=worker_id,
                                output_json=None,
                                error=f"HTTP worker response exceeded max payload size ({max_bytes} bytes)",
                                result_ttl_seconds=int(ep["result_ttl_seconds"]),
                            )
                            self.notify_job_done(job_id)
                            return
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    ctype = resp.headers.get("content-type", "")
                    if resp.status_code >= 400:
                        err_txt = _sanitize_text(raw_bytes.decode("utf-8", errors="replace"), 1024)
                        self.db.complete_job_attempt(
                            attempt_id=attempt_id,
                            worker_id=worker_id,
                            output_json=None,
                            error=f"HTTP {resp.status_code}: {err_txt}",
                            result_ttl_seconds=int(ep["result_ttl_seconds"]),
                        )
                    else:
                        if "application/json" in ctype.lower():
                            parsed = json.loads(raw_bytes.decode("utf-8"))
                            out_json = json.dumps(parsed, ensure_ascii=False)
                        else:
                            # Try JSON first, otherwise wrap text payload cleanly
                            txt = raw_bytes.decode("utf-8", errors="replace")
                            try:
                                parsed = json.loads(txt)
                                out_json = json.dumps(parsed, ensure_ascii=False)
                            except ValueError:
                                out_json = json.dumps(
                                    {"text": txt, "contentType": ctype}, ensure_ascii=False
                                )
                        self.db.complete_job_attempt(
                            attempt_id=attempt_id,
                            worker_id=worker_id,
                            output_json=out_json,
                            error=None,
                            result_ttl_seconds=int(ep["result_ttl_seconds"]),
                        )
                    self.notify_job_done(job_id)
        except httpx.TimeoutException:
            self.db.cancel_job(
                ep["id"],
                job_id,
                reason=f"HTTP worker execution timed out after {timeout_sec}s",
                timed_out=True,
            )
            self.notify_job_done(job_id)
            await self._stop_and_remove_worker(worker_id, reason="HTTP job timed out")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.db.complete_job_attempt(
                attempt_id=attempt_id,
                worker_id=worker_id,
                output_json=None,
                error=f"HTTP worker request error: {_sanitize_text(str(exc), 512)}",
                result_ttl_seconds=int(ep["result_ttl_seconds"]),
            )
            self.notify_job_done(job_id)

    async def _recycle_http_worker_for_cancel(self, worker_id: str, reason: str) -> None:
        task = self._worker_tasks.get(worker_id)
        if task is not None and not task.done():
            task.cancel()
        await self._stop_and_remove_worker(worker_id, reason=reason)

    # ------------------------------------------------------------------
    # SDK Callback Helpers (used by worker_callback.py)
    # ------------------------------------------------------------------

    def verify_worker_auth(
        self,
        *,
        endpoint_id: str,
        worker_id: str,
        auth_header: str | None,
        peer_ip: str | None,
        enforce_peer_ip: bool = True,
    ) -> tuple[dict[str, Any] | None, int, str]:
        """Validate worker token, scope, and peer IP. Returns (worker_row, http_status, detail)."""
        if not auth_header:
            return None, 401, "Missing Authorization header"
        wrow = self.db.get_worker(worker_id)
        if wrow is None:
            return None, 401, "Unknown worker"
        if wrow["endpoint_id"] != endpoint_id:
            return None, 403, "Worker does not belong to endpoint"
        if wrow["status"] == WorkerStatus.STOPPED.value:
            return None, 401, "Worker token revoked"
        provided_hash = _hash_token(auth_header.strip())
        if not hmac.compare_digest(provided_hash, wrow["token_hash"]):
            return None, 401, "Invalid worker token"
        if enforce_peer_ip:
            if not wrow["container_ip"]:
                # The worker can call back before its launch has been recorded.
                return None, 429, "Worker address not registered yet"
            if peer_ip != wrow["container_ip"]:
                return None, 403, "Peer IP mismatch"
        return wrow, 200, "ok"

    def record_worker_heartbeat(
        self,
        *,
        endpoint_id: str,
        worker_id: str,
        job_ids_csv: str | None,
        unhealthy_status: str | None,
        unhealthy_check: str | None,
        unhealthy_reason: str | None,
    ) -> None:
        now_mono = time.monotonic()
        self._heartbeats[worker_id] = now_mono
        self._heartbeat_iso[worker_id] = utc_now_iso()

        if unhealthy_status and unhealthy_status.lower() == "unhealthy":
            reason = _sanitize_text(
                f"Worker fitness check failed ({unhealthy_check or 'unknown'}): {unhealthy_reason or 'unhealthy'}",
                512,
            )
            self._record_endpoint_startup_failure(endpoint_id, reason or "Worker unhealthy")
            self.db.update_worker(worker_id, status=WorkerStatus.ERROR.value, error=reason)
            asyncio.create_task(self._stop_and_remove_worker(worker_id, reason=reason or "unhealthy"))
            return

        reported: set[str] = set()
        if job_ids_csv:
            reported = {p.strip() for p in job_ids_csv.split(",") if p.strip()}
        if reported:
            self.db.ack_attempts(worker_id, list(reported))
        # Clear any STOPPING leases that the worker's ping confirms are no longer running
        self.db.clear_stopping_attempts_not_in(worker_id, reported)

    def mark_worker_ready_on_job_take(self, endpoint_id: str, worker_id: str) -> None:
        self._heartbeats[worker_id] = time.monotonic()
        self._heartbeat_iso[worker_id] = utc_now_iso()
        w = self.db.get_worker(worker_id)
        if w and w["status"] == WorkerStatus.INITIALIZING.value:
            now = utc_now_iso()
            self.db.update_worker(
                worker_id, status=WorkerStatus.IDLE.value, ready_at=now, idle_since=now
            )
            self.db.update_endpoint(
                endpoint_id, consecutive_failures=0, backoff_until=None, last_error=None
            )

    def schedule_worker_recycle(self, worker_id: str, reason: str) -> None:
        self.db.update_worker(worker_id, status=WorkerStatus.DRAINING.value)
        self.notify_worker_stop(worker_id)
        asyncio.create_task(self._stop_and_remove_worker(worker_id, reason=reason))

    # ------------------------------------------------------------------
    # Worker Teardown & Startup Failure Backoff
    # ------------------------------------------------------------------

    def _record_endpoint_startup_failure(self, endpoint_id: str, reason: str) -> None:
        ep = self.db.get_endpoint_or_none(endpoint_id)
        if ep is None or ep["status"] == EndpointStatus.DELETING.value:
            return
        failures = int(ep["consecutive_failures"]) + 1
        sanitized = _sanitize_text(reason, 1024) or "Startup failure"
        if failures >= MAX_CONSECUTIVE_STARTUP_FAILURES:
            self.db.update_endpoint(
                endpoint_id,
                status=EndpointStatus.UNHEALTHY.value,
                consecutive_failures=failures,
                last_error=sanitized,
                backoff_until=None,
            )
            self.db.fail_queued_jobs_for_endpoint(
                endpoint_id, f"Endpoint marked UNHEALTHY after {failures} startup failures: {sanitized}"
            )
        else:
            delay = BACKOFF_SCHEDULE_SECONDS[min(failures - 1, len(BACKOFF_SCHEDULE_SECONDS) - 1)]
            backoff_until = (datetime.now(UTC) + timedelta(seconds=delay)).isoformat()
            self.db.update_endpoint(
                endpoint_id,
                consecutive_failures=failures,
                backoff_until=backoff_until,
                last_error=sanitized,
            )

    async def _remove_worker_container(self, worker_id: str, container_id: str) -> bool:
        """Remove a worker's container; True once it can no longer be using a GPU.

        A container owned by another rigpod instance is left alone, and its GPU stays reserved
        here for as long as it runs.
        """
        try:
            state = await asyncio.to_thread(self.runtime.inspect_container, container_id)
            if state is None:
                return True
            if not state.is_owned_by(self.config.instance_id, worker_id):
                if container_id not in self._foreign_containers:
                    self._foreign_containers.add(container_id)
                    logger.warning(
                        "Container %s of worker %s belongs to another rigpod instance; not removing it",
                        container_id,
                        worker_id,
                    )
                return not state.running
            if state.running:
                await asyncio.to_thread(self.runtime.stop_container, container_id, 5)
            await asyncio.to_thread(self.runtime.remove_container, container_id, True)
            state = await asyncio.to_thread(self.runtime.inspect_container, container_id)
            return state is None or not state.running
        except Exception as exc:
            logger.warning(
                "Failed confirming exit of worker %s (%s): %s", worker_id, container_id, exc
            )
            return False

    async def _stop_and_remove_worker(self, worker_id: str, *, reason: str) -> bool:
        """Stop & remove worker container; release GPU ONLY after Docker confirms exit/absence."""
        if worker_id in self._stopping_workers:
            return False
        self._stopping_workers.add(worker_id)
        try:
            w = self.db.get_worker(worker_id)
            if w is None:
                return True
            self.db.update_worker(worker_id, status=WorkerStatus.DRAINING.value)
            cid = w["container_id"]
            confirmed_gone = not cid or await self._remove_worker_container(worker_id, cid)

            self.db.abandon_worker_attempts_and_requeue_or_fail(
                worker_id, error_reason=reason
            )

            if not confirmed_gone:
                # Retain GPU reservation until reconciler confirms container exited!
                self.db.update_worker(
                    worker_id,
                    status=WorkerStatus.UNCERTAIN.value,
                    error=f"Container removal unconfirmed: {reason}",
                )
                return False

            released = self.db.release_gpus_for_worker(worker_id)
            self._heartbeats.pop(worker_id, None)
            self._heartbeat_iso.pop(worker_id, None)
            self._worker_stop_events.pop(worker_id, None)
            self.db.update_worker(
                worker_id,
                status=WorkerStatus.STOPPED.value,
                token_hash="",
                stopped_at=utc_now_iso(),
                error=reason if w["status"] == WorkerStatus.ERROR.value else None,
            )
            if released and self._on_gpu_freed:
                await self._on_gpu_freed()
            return True
        finally:
            self._stopping_workers.discard(worker_id)

    def _resolve_registry_auth(
        self, registry_id: str | None, image: str
    ) -> dict[str, str] | None:
        reg_row: dict[str, Any] | None = None
        if registry_id:
            reg_row = self.db.get_registry(registry_id)
            if reg_row["server"].lower() != image_registry_host(image).lower():
                raise ValidationError(
                    f"Registry {reg_row['name']!r} ({reg_row['server']}) does not match image {image!r}"
                )
        else:
            reg_row = self.db.find_registry_for_image(image)
        if not reg_row:
            return None
        return {
            "username": reg_row["username"],
            "password": self.secret_box.decrypt(reg_row["encrypted_password"]),
        }

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _row_to_endpoint(self, row: dict[str, Any]) -> EndpointResponse:
        eid = row["id"]
        workers_rows = self.db.list_workers(eid, live_only=True)
        workers: list[EndpointWorkerSummary] = []
        health = EndpointHealthSummary()
        for wr in workers_rows:
            wst = WorkerStatus(wr["status"])
            active_leases = self.db.count_active_leases_for_worker(wr["id"])
            if wst in (WorkerStatus.PROVISIONING, WorkerStatus.INITIALIZING):
                health.workersInitializing += 1
            elif wst == WorkerStatus.IDLE:
                health.workersIdle += 1
            elif wst == WorkerStatus.RUNNING:
                health.workersRunning += 1
            elif wst == WorkerStatus.DRAINING:
                health.workersDraining += 1
            workers.append(
                EndpointWorkerSummary(
                    workerId=wr["id"],
                    status=wst,
                    configVersion=int(wr["config_version"]),
                    containerId=wr["container_id"],
                    assignedGpuIds=json.loads(wr["assigned_gpu_ids_json"] or "[]"),
                    activeLeases=active_leases,
                    jobsCompleted=int(wr["jobs_completed"]),
                    jobsFailed=int(wr["jobs_failed"]),
                    idleSince=wr["idle_since"],
                    lastHeartbeatAt=self._heartbeat_iso.get(wr["id"]),
                    error=wr["error"],
                    createdAt=wr["created_at"],
                )
            )
        counts = self.db.get_endpoint_job_counts(eid)
        health.jobsInQueue = counts.get(JobStatus.IN_QUEUE.value, 0)
        health.jobsInProgress = counts.get(JobStatus.IN_PROGRESS.value, 0)
        health.jobsCompleted = counts.get(JobStatus.COMPLETED.value, 0)
        health.jobsFailed = counts.get(JobStatus.FAILED.value, 0)

        env_redacted = redact_env(self.secret_box.unseal_env_for_display(row["env_json"]))
        sec_names = json.loads(row["secret_names_json"] or "[]")
        for sn in sec_names:
            env_redacted.setdefault(sn, "***REDACTED***")

        return EndpointResponse(
            endpointId=eid,
            name=row["name"],
            description=row["description"],
            status=EndpointStatus(row["status"]),
            configVersion=int(row["config_version"]),
            image=row["image"],
            workerMode=WorkerMode(row["worker_mode"]),
            gpuCount=int(row["gpu_count"]),
            gpuShared=bool(row["gpu_shared"]),
            command=json.loads(row["command_json"]) if row["command_json"] else None,
            workdir=row["workdir"],
            env=env_redacted,
            secretNames=sec_names,
            volumes=[
                VolumeMountSpec.model_validate(v)
                for v in json.loads(row["volumes_json"] or "[]")
            ],
            registryId=row["registry_id"],
            shmSizeMb=int(row["shm_size_mb"]),
            memoryLimitMb=row["memory_limit_mb"],
            cpuCount=row["cpu_count"],
            noNewPrivileges=bool(row["no_new_privileges"]),
            httpPort=int(row["http_port"]),
            httpHealthPath=row["http_health_path"],
            httpInvokePath=row["http_invoke_path"],
            httpEnvelope=row["http_envelope"],
            minWorkers=int(row["min_workers"]),
            maxWorkers=int(row["max_workers"]),
            idleTimeoutSeconds=int(row["idle_timeout_seconds"]),
            startupTimeoutSeconds=int(row["startup_timeout_seconds"]),
            executionTimeoutSeconds=int(row["execution_timeout_seconds"]),
            queueTtlSeconds=int(row["queue_ttl_seconds"]),
            resultTtlSeconds=int(row["result_ttl_seconds"]),
            maxRetries=int(row["max_retries"]),
            pingIntervalMs=int(row["ping_interval_ms"]),
            consecutiveFailures=int(row["consecutive_failures"]),
            lastError=row["last_error"],
            warnings=json.loads(row["warnings_json"] or "[]"),
            health=health,
            workers=workers,
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )

    @staticmethod
    def _row_to_job(
        row: dict[str, Any],
        *,
        include_payloads: bool = True,
        stream_chunks: list[JobStreamChunk] | None = None,
        next_since_seq: int | None = None,
        max_output_chars: int | None = None,
    ) -> JobResponse:
        inp = json.loads(row["input_json"]) if include_payloads and row["input_json"] else None
        out = None
        out_truncated = False
        if include_payloads and row["output_json"] is not None:
            raw_out = row["output_json"]
            if max_output_chars is not None and len(raw_out) > max_output_chars:
                out = raw_out[:max_output_chars]
                out_truncated = True
            else:
                try:
                    out = json.loads(raw_out)
                except ValueError:
                    out = raw_out
        prog = json.loads(row["progress_json"]) if row["progress_json"] else None
        return JobResponse(
            jobId=row["id"],
            endpointId=row["endpoint_id"],
            status=JobStatus(row["status"]),
            workerId=row["worker_id"],
            input=inp,
            output=out,
            outputTruncated=out_truncated,
            progress=prog,
            error=row["error"],
            attempts=int(row["attempts"]),
            maxRetries=int(row["max_retries"]),
            streamChunks=stream_chunks,
            nextSinceSeq=next_since_seq,
            streamTruncated=bool(row["stream_truncated"]),
            requestKey=row["request_key"],
            createdAt=row["created_at"],
            startedAt=row["started_at"],
            finishedAt=row["finished_at"],
            updatedAt=row["updated_at"],
        )
