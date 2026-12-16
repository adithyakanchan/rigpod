"""Core rigpod control plane: pods, GPU sharing, FIFO queue, auto-stop, templates, volumes, secrets, registries, and reconciler."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets as py_secrets
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rigpod.config import RigpodConfig
from rigpod.crypto import SecretBox
from rigpod.db import StateDB, image_registry_host, utc_now_iso
from rigpod.errors import (
    ConflictError,
    InsufficientResourcesError,
    RigpodError,
    ValidationError,
)
from rigpod.gpu import GpuProvider, RawGpuInfo, raw_gpu_to_info
from rigpod.models import (
    SSH_KEY_PREFIXES,
    CapacityResponse,
    CreatePodRequest,
    CreateRegistryRequest,
    CreateSecretRequest,
    CreateTemplateRequest,
    CreateVolumeRequest,
    DeletePodResponse,
    DeleteVolumeResponse,
    ExecPodRequest,
    ExecPodResponse,
    JupyterUrlResponse,
    PodAccessInfo,
    PodLogsResponse,
    PodResponse,
    PodStatus,
    PortMapping,
    ProcessResponse,
    ProcessStatus,
    PullProgress,
    RegistryMetadataResponse,
    SecretMetadataResponse,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
    TemplateResponse,
    UpdatePodRequest,
    VolumeMountSpec,
    VolumeResponse,
    canonical_request_fingerprint,
    parse_port_spec,
    redact_env,
)
from rigpod.runtime.base import (
    ContainerEvent,
    ContainerRuntime,
    ContainerSpec,
    ContainerState,
    VolumeBind,
)
from rigpod.serverless import ServerlessManager, resolve_secret_names

logger = logging.getLogger(__name__)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _ensure_port(ports: list[str], port_num: int, spec_to_add: str) -> list[str]:
    out = list(ports)
    for existing in out:
        p, _, _ = parse_port_spec(existing)
        if p == port_num:
            return out
    out.append(spec_to_add)
    return out


class RigpodService:
    """Owns pod state, GPU reservations, queue scheduler, auto-stop, templates/volumes/secrets/registries, and reconciliation."""

    def __init__(
        self,
        config: RigpodConfig,
        db: StateDB,
        runtime: ContainerRuntime,
        gpu_provider: GpuProvider,
        *,
        start_callback_server: bool = True,
    ) -> None:
        self.config = config
        self.db = db
        self.runtime = runtime
        self.gpu_provider = gpu_provider
        self.secret_box = SecretBox(config.master_key_path)
        self._gpu_alloc_lock = asyncio.Lock()
        self.serverless = ServerlessManager(
            config=config,
            db=db,
            runtime=runtime,
            gpu_provider=gpu_provider,
            secret_box=self.secret_box,
            on_gpu_freed=self._drain_queue,
            start_callback_server=start_callback_server,
            gpu_alloc_lock=self._gpu_alloc_lock,
        )
        self._bg_tasks: dict[str, asyncio.Task[None]] = {}
        self._lifecycle_busy: set[str] = set()
        self._reconcile_lock = asyncio.Lock()
        self._stop_event = threading.Event()
        self._reconcile_task: asyncio.Task[None] | None = None
        self._event_thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _protect_legacy_credentials(self) -> None:
        """Encrypt credentials that versions before 0.4.0 stored as plaintext."""
        box = self.secret_box

        def seal_env(stored: str) -> str:
            return stored if stored == "{}" else box.ensure_sealed(stored)

        def drop_url_token(stored: str) -> str:
            info = PodAccessInfo.model_validate_json(stored)
            if not info.jupyterUrl or "?" not in info.jupyterUrl:
                return stored
            info.jupyterUrl = info.jupyterUrl.split("?", 1)[0]
            return info.model_dump_json()

        changed = 0
        for table in ("pods", "templates", "endpoints"):
            changed += self.db.rewrite_column(table, "env_json", seal_env)
        changed += self.db.rewrite_column("pods", "jupyter_token", box.ensure_sealed)
        changed += self.db.rewrite_column("pods", "access_info_json", drop_url_token)
        for table in ("pods", "serverless_jobs"):
            changed += self.db.rewrite_column(table, "request_fingerprint", box.ensure_fingerprint)
        self.db.scrub_deleted_data(force=changed > 0)
        if changed:
            logger.info("Encrypted %d credential fields stored by an older version", changed)

    async def start(self) -> None:
        """Start reconciler, serverless manager, and Docker event watcher."""
        self._protect_legacy_credentials()
        self._loop = asyncio.get_running_loop()
        self._stop_event.clear()
        await self.serverless.start()
        await self.reconcile_once(is_startup=True)
        self._reconcile_task = asyncio.create_task(self._periodic_reconcile_loop())
        self._event_thread = threading.Thread(
            target=self._event_watch_loop, name="rigpod-docker-events", daemon=True
        )
        self._event_thread.start()

    async def stop(self) -> None:
        """Stop background loops cleanly."""
        self._stop_event.set()
        await self.serverless.stop()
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

        allocs = self.db.get_gpu_allocations()
        reclaimable_uuids = self.db.get_reclaimable_gpu_uuids()
        gpus = [
            raw_gpu_to_info(g, allocs.get(g.uuid), reclaimable=(g.uuid in reclaimable_uuids))
            for g in raw_gpus
        ]
        free_gpu_count = sum(1 for g in gpus if g.sharingMode == "free")
        reclaimable_gpu_count = sum(1 for g in gpus if g.reclaimable)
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
        queued_pods = sum(1 for p in pods if p["status"] == PodStatus.QUEUED.value)
        endpoints = self.db.list_endpoints()
        live_workers = self.db.list_workers(live_only=True)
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
            reclaimableGpuCount=reclaimable_gpu_count,
            totalGpuCount=len(gpus),
            dockerAvailable=rt_info.docker_available,
            dockerVersion=rt_info.docker_version,
            cdiAvailable=cdi_avail,
            dataDisk=data_disk,
            dockerDisk=docker_disk,
            activePodCount=active_pods,
            queuedPodCount=queued_pods,
            totalPodCount=len(pods),
            endpointCount=len(endpoints),
            activeWorkerCount=len(live_workers),
        )

    # ------------------------------------------------------------------
    # Helpers: SSH key, warnings, auth, access info
    # ------------------------------------------------------------------

    def _resolve_ssh_public_key(self, explicit_key: str | None) -> str:
        if explicit_key:
            return explicit_key
        if self.config.default_ssh_public_key:
            return self.config.default_ssh_public_key.strip()
        # Look for owner's existing SSH public key on the host
        ssh_dir = Path.home() / ".ssh"
        for names in (("authorized_keys",), ("id_ed25519.pub", "id_rsa.pub")):
            keys: dict[str, str] = {}  # key material -> full line, so comments don't matter
            for name in names:
                try:
                    text = (ssh_dir / name).read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith(SSH_KEY_PREFIXES):
                        keys.setdefault(s.split()[1], s)
            if len(keys) > 1:
                # Guessing could give someone else's laptop root in this pod.
                raise ValidationError(
                    f"Found {len(keys)} SSH keys in ~/.ssh on the host. Pass `sshPublicKey`, or set "
                    "`default_ssh_public_key` in config.toml, to choose which one may log in."
                )
            if keys:
                return next(iter(keys.values()))
        raise ValidationError(
            "enableSsh=true requires an SSH public key (pass `sshPublicKey`, set `default_ssh_public_key` "
            "in config.toml, or ensure ~/.ssh/authorized_keys exists on the host)."
        )

    def _compute_gpu_warnings(
        self,
        assigned_uuids: list[str],
        raw_gpus: list[RawGpuInfo],
        *,
        gpu_shared: bool = False,
        pod_id: str | None = None,
    ) -> list[str]:
        by_uuid = {g.uuid: g for g in raw_gpus}
        allocs = self.db.get_gpu_allocations()
        warnings: list[str] = []
        for uid in assigned_uuids:
            g = by_uuid.get(uid)
            if g and g.memory_total_mb > 0:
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
            if gpu_shared:
                others = [
                    f"{ot}:{oid}"
                    for ot, oid, _ in allocs.get(uid, [])
                    if not (ot == "pod" and oid == pod_id)
                ]
                if others:
                    warnings.append(
                        f"GPU {uid} is shared with {others}; VRAM is not hard-capped per pod and processes can OOM each other."
                    )
        return warnings

    def _resolve_registry_auth(
        self, registry_id: str | None, image: str
    ) -> dict[str, str] | None:
        reg_row: dict[str, Any] | None = None
        if registry_id:
            reg_row = self.db.get_registry(registry_id)
            if reg_row["server"].lower() != image_registry_host(image).lower():
                raise ValidationError(
                    f"Registry {reg_row['name']!r} ({reg_row['server']}) does not match image registry {image_registry_host(image)!r}."
                )
        else:
            reg_row = self.db.find_registry_for_image(image)
        if not reg_row:
            return None
        password = self.secret_box.decrypt(reg_row["encrypted_password"])
        return {
            "username": reg_row["username"],
            "password": password,
        }

    def _resolve_volumes_for_pod(
        self, volumes: list[VolumeMountSpec]
    ) -> list[dict[str, Any]]:
        seen_paths: set[str] = set()
        resolved: list[dict[str, Any]] = []
        for v in volumes:
            vol_row = self.db.get_volume(v.volumeId)
            if v.mountPath in seen_paths:
                raise ValidationError(f"Duplicate volume mountPath: {v.mountPath!r}")
            seen_paths.add(v.mountPath)
            resolved.append(
                {
                    "volumeId": vol_row["id"],
                    "mountPath": v.mountPath,
                    "readOnly": v.readOnly,
                }
            )
        return resolved

    def _validate_secrets_exist(self, secret_names: list[str]) -> list[str]:
        deduped: list[str] = []
        for name in secret_names:
            self.db.get_secret(name)
            if name not in deduped:
                deduped.append(name)
        return deduped

    async def _setup_pod_access(
        self, row: dict[str, Any], state: ContainerState
    ) -> tuple[PodAccessInfo | None, list[str]]:
        enable_ssh = bool(row["enable_ssh"])
        enable_jupyter = bool(row["enable_jupyter"])
        if not enable_ssh and not enable_jupyter:
            return None, []

        info = PodAccessInfo()
        warnings: list[str] = []
        port_by_container = {p.containerPort: p for p in state.ports}
        ssh_target = self.config.ssh_host or "<gpu-host>"

        if enable_ssh:
            pubkey = row["ssh_public_key"] or ""
            ok, note = await asyncio.to_thread(
                self.runtime.start_ssh_daemon,
                state.container_id,
                public_key=pubkey,
            )
            info.sshReady = ok
            info.sshNote = note
            if not ok:
                warnings.append(note)
            p22 = port_by_container.get(22)
            if p22 and p22.hostPort:
                host_ip = "127.0.0.1" if p22.hostIp in ("0.0.0.0", "::", "") else p22.hostIp
                info.sshCommand = f"ssh -p {p22.hostPort} root@{host_ip}"
                if p22.hostIp in ("127.0.0.1", "localhost", "::1"):
                    info.sshJumpCommand = f"ssh -J {ssh_target} -p {p22.hostPort} root@127.0.0.1"

        if enable_jupyter:
            # A new token per start: the previous Jupyter process died with the container.
            token = py_secrets.token_urlsafe(24)
            self.db.update_pod(row["id"], jupyter_token=self.secret_box.seal(token))
            ok, note = await asyncio.to_thread(
                self.runtime.start_jupyter_server,
                state.container_id,
                token=token,
                workdir=row["workdir"],
            )
            info.jupyterReady = ok
            info.jupyterNote = note
            if ok:
                info.jupyterNote = f"{note}. Run `rigpod jupyter {row['id']}` for the sign-in link."
            else:
                warnings.append(note)
            p8888 = port_by_container.get(8888)
            if p8888 and p8888.hostPort:
                host_ip = "127.0.0.1" if p8888.hostIp in ("0.0.0.0", "::", "") else p8888.hostIp
                info.jupyterUrl = f"http://{host_ip}:{p8888.hostPort}/"
                if p8888.hostIp in ("127.0.0.1", "localhost", "::1"):
                    info.jupyterTunnelCommand = (
                        f"ssh -N -L {p8888.hostPort}:127.0.0.1:{p8888.hostPort} {ssh_target}"
                    )

        return info, warnings

    async def get_jupyter_url(self, pod_id: str) -> JupyterUrlResponse:
        """Return the sign-in link with its token. Kept out of every other response."""
        row = self._require_running_pod(pod_id)
        info = (
            PodAccessInfo.model_validate_json(row["access_info_json"])
            if row["access_info_json"]
            else None
        )
        if not (info and info.jupyterReady and info.jupyterUrl and row["jupyter_token"]):
            raise ConflictError(f"Jupyter is not running in pod {row['id']!r}")
        token = self.secret_box.unseal(row["jupyter_token"])
        return JupyterUrlResponse(
            podId=row["id"],
            jupyterUrl=f"{info.jupyterUrl}?token={token}",
            jupyterTunnelCommand=info.jupyterTunnelCommand,
        )

    def _require_owned(self, state: ContainerState | None, pod_id: str) -> None:
        """Refuse to change a container that belongs to another rigpod instance."""
        if state is not None and not state.is_owned_by(self.config.instance_id, pod_id):
            raise ConflictError(
                f"Container {state.container_id} of pod {pod_id!r} belongs to another rigpod "
                "instance (was this data directory copied or moved?). If you are sure it is "
                f"unused, remove it with `docker rm -f {state.container_id}` and try again.",
                details={"foreignContainer": True},
            )

    @staticmethod
    def _compute_auto_stop_at(auto_stop_minutes: int | None) -> str | None:
        if not auto_stop_minutes:
            return None
        return (datetime.now(UTC) + timedelta(minutes=auto_stop_minutes)).isoformat()

    # ------------------------------------------------------------------
    # Pods
    # ------------------------------------------------------------------

    async def create_pod(self, req: CreatePodRequest) -> PodResponse:
        # Merge template defaults if templateId specified
        tmpl: dict[str, Any] | None = None
        if req.templateId:
            tmpl = self.db.get_template(req.templateId)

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
        keep_alive = (
            req.keepAlive
            if req.keepAlive is not None
            else (bool(tmpl["keep_alive"]) if tmpl else False)
        )
        command = (
            req.command
            if req.command is not None
            else (json.loads(tmpl["command_json"]) if tmpl and tmpl["command_json"] else None)
        )
        workdir = req.workdir or (tmpl["workdir"] if tmpl else "/workspace")
        enable_ssh = (
            req.enableSsh
            if req.enableSsh is not None
            else (bool(tmpl["enable_ssh"]) if tmpl else False)
        )
        enable_jupyter = (
            req.enableJupyter
            if req.enableJupyter is not None
            else (bool(tmpl["enable_jupyter"]) if tmpl else False)
        )
        auto_stop_minutes = (
            req.autoStopAfterMinutes
            if req.autoStopAfterMinutes is not None
            else (tmpl["auto_stop_minutes"] if tmpl else None)
        )
        registry_id = req.registryId or (tmpl["registry_id"] if tmpl else None)
        if registry_id:
            reg_row = self.db.get_registry(registry_id)
            if reg_row["server"].lower() != image_registry_host(image).lower():
                raise ValidationError(
                    f"Registry {reg_row['name']!r} ({reg_row['server']}) does not match image registry {image_registry_host(image)!r}."
                )
            registry_id = reg_row["id"]

        merged_env: dict[str, str] = {}
        if tmpl and tmpl["env_json"]:
            merged_env.update(self.secret_box.unseal_env(tmpl["env_json"]))
        if req.env:
            merged_env.update(req.env)

        merged_ports: list[str] = []
        if tmpl and tmpl["ports_spec_json"]:
            merged_ports.extend(json.loads(tmpl["ports_spec_json"]))
        if req.ports:
            for p in req.ports:
                if p not in merged_ports:
                    merged_ports.append(p)
        if enable_ssh:
            merged_ports = _ensure_port(merged_ports, 22, "22/tcp")
        if enable_jupyter:
            merged_ports = _ensure_port(merged_ports, 8888, "8888/http")

        ssh_public_key = self._resolve_ssh_public_key(req.sshPublicKey) if enable_ssh else None

        secret_names = self._validate_secrets_exist(
            resolve_secret_names(
                requested=req.secretNames,
                inherited=json.loads(tmpl["secret_names_json"] or "[]") if tmpl else [],
                image_changed=bool(tmpl) and image != tmpl["image"],
            )
        )

        volumes_resolved = self._resolve_volumes_for_pod(req.volumes or [])

        mem_total_mb, _ = await asyncio.to_thread(self.gpu_provider.host_memory_mb)
        max_allowed_shm = max(64, int(mem_total_mb * 0.75))
        default_shm = max(64, min(self.config.default_shm_mb, mem_total_mb // 2))
        requested_shm = (
            req.shmSizeMb
            if req.shmSizeMb is not None
            else (tmpl["shm_size_mb"] if tmpl else None)
        )
        if requested_shm is not None:
            if requested_shm > max_allowed_shm:
                raise ValidationError(
                    f"shmSizeMb ({requested_shm}) exceeds 75% of host RAM ({max_allowed_shm} MB)"
                )
            shm_size_mb = requested_shm
        else:
            shm_size_mb = default_shm

        req_mem = (
            req.memoryLimitMb
            if req.memoryLimitMb is not None
            else (tmpl["memory_limit_mb"] if tmpl else None)
        )
        memory_limit_mb = (
            req_mem
            if req_mem is not None
            else (
                self.config.default_memory_limit_mb
                if self.config.default_memory_limit_mb is not None
                else max(256, int(mem_total_mb * 0.90))
            )
        )
        cpu_count = (
            req.cpuCount
            if req.cpuCount is not None
            else (tmpl["cpu_count"] if tmpl else None)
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
            self.secret_box.fingerprint(
                json.dumps(canonical_request_fingerprint(req), sort_keys=True)
            )
            if req.requestKey is not None
            else None
        )

        # Serialize idle-worker preemption + pod GPU reservation under `_gpu_alloc_lock` (zero handoff race!)
        async with self._gpu_alloc_lock:
            if gpu_count > 0:
                await self.serverless.preempt_idle_workers_if_needed(
                    needed_gpu_count=gpu_count,
                    gpu_shared=gpu_shared,
                    available_gpu_uuids=available_uuids,
                    requested_gpu_ids=req.gpuIds,
                )

            row, is_new = self.db.create_pod_with_reservation(
                pod_id=pod_id,
                name=req.name,
                image=image,
                gpu_count=gpu_count,
                gpu_shared=gpu_shared,
                queue_if_busy=req.queueIfBusy,
                requested_gpu_ids=req.gpuIds,
                available_gpu_uuids=available_uuids,
                workdir=workdir,
                workspace_path=workspace_path,
                shm_size_mb=shm_size_mb,
                memory_limit_mb=memory_limit_mb,
                cpu_count=cpu_count,
                keep_alive=keep_alive,
                command=command,
                env_json=self.secret_box.seal_env(merged_env),
                ports_spec=merged_ports,
                enable_ssh=enable_ssh,
                ssh_public_key=ssh_public_key,
                enable_jupyter=enable_jupyter,
                auto_stop_minutes=auto_stop_minutes,
                volumes_json=json.dumps(volumes_resolved),
                secret_names=secret_names,
                registry_id=registry_id,
                template_id=tmpl["id"] if tmpl else None,
                warnings=[],
                request_key=req.requestKey,
                request_fingerprint=fingerprint,
            )

        if not is_new:
            return self._row_to_pod(row)

        if row["status"] == PodStatus.QUEUED.value:
            return self._row_to_pod(row)

        assigned_uuids = json.loads(row["assigned_gpu_ids_json"] or "[]")
        warnings = self._compute_gpu_warnings(
            assigned_uuids, raw_gpus, gpu_shared=gpu_shared, pod_id=pod_id
        )
        if warnings:
            row = self.db.update_pod(pod_id, warnings_json=json.dumps(warnings))

        self._spawn_provision_task(pod_id)
        return self._row_to_pod(row)

    def _spawn_provision_task(self, pod_id: str) -> None:
        task = asyncio.create_task(self._provision_pod(pod_id))
        self._bg_tasks[pod_id] = task
        task.add_done_callback(lambda _t, pid=pod_id: self._bg_tasks.pop(pid, None))

    async def _provision_pod(self, pod_id: str) -> None:
        container_id: str | None = None
        try:
            row = self.db.get_pod_or_none(pod_id)
            if row is None:
                return

            image = row["image"]
            exists = await asyncio.to_thread(self.runtime.image_exists, image)
            if not exists:
                auth_cfg = self._resolve_registry_auth(row["registry_id"], image)

                def _on_progress(prog: PullProgress) -> None:
                    if self.db.get_pod_or_none(pod_id) is None:
                        return
                    self.db.update_pod(
                        pod_id, pull_progress_json=prog.model_dump_json()
                    )

                await asyncio.to_thread(
                    self.runtime.pull_image, image, _on_progress, auth_cfg
                )
            else:
                self.db.update_pod(
                    pod_id,
                    pull_progress_json=PullProgress(
                        status="cached", message="Image already present locally", percent=100.0
                    ).model_dump_json(),
                )

            row = self.db.get_pod_or_none(pod_id)
            if row is None:
                return

            self.db.update_pod(pod_id, status=PodStatus.STARTING.value)
            spec = await self._build_container_spec(row)
            state = await asyncio.to_thread(self.runtime.create_and_start_container, spec)
            container_id = state.container_id

            if self.db.get_pod_or_none(pod_id) is None:
                await asyncio.to_thread(self.runtime.remove_container, container_id, True)
                return

            await self._finalize_running_or_exited(pod_id, row, state)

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
                await self._drain_queue()

    async def _finalize_running_or_exited(
        self, pod_id: str, row: dict[str, Any], state: ContainerState
    ) -> dict[str, Any]:
        assigned_uuids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
        gpu_healthy: bool | None = None
        gpu_detail: str | None = None
        access_info: PodAccessInfo | None = None
        extra_warnings: list[str] = []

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

        if state.running:
            access_info, extra_warnings = await self._setup_pod_access(row, state)

        warnings: list[str] = json.loads(row["warnings_json"] or "[]")
        for w in extra_warnings:
            if w not in warnings:
                warnings.append(w)

        ports_json = json.dumps([p.model_dump() for p in state.ports])
        if state.running:
            auto_stop_at = self._compute_auto_stop_at(row["auto_stop_minutes"])
            return self.db.update_pod(
                pod_id,
                status=PodStatus.RUNNING.value,
                container_id=state.container_id,
                container_name=state.container_name,
                container_started_at=state.started_at,
                gpu_healthy=(1 if gpu_healthy else 0) if gpu_healthy is not None else None,
                gpu_health_detail=gpu_detail,
                ports_bound_json=ports_json,
                access_info_json=access_info.model_dump_json() if access_info else None,
                warnings_json=json.dumps(warnings),
                auto_stop_at=auto_stop_at,
                auto_stopped=0,
                started_at=state.started_at or utc_now_iso(),
                stopped_at=None,
                exit_code=None,
                error=None,
            )

        self.db.release_gpus_for_pod(pod_id)
        updated = self.db.update_pod(
            pod_id,
            status=PodStatus.EXITED.value,
            container_id=state.container_id,
            container_name=state.container_name,
            container_started_at=state.started_at,
            gpu_healthy=(1 if gpu_healthy else 0) if gpu_healthy is not None else None,
            gpu_health_detail=gpu_detail,
            ports_bound_json=ports_json,
            access_info_json=None,
            warnings_json=json.dumps(warnings),
            auto_stop_at=None,
            exit_code=state.exit_code,
            stopped_at=state.finished_at or utc_now_iso(),
            error=state.error,
        )
        await self._drain_queue()
        return updated

    async def _build_container_spec(self, row: dict[str, Any]) -> ContainerSpec:
        assigned_uuids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")
        cdi_uuids = await asyncio.to_thread(self.gpu_provider.detect_cdi_uuids)
        use_cdi = bool(assigned_uuids) and all(u in cdi_uuids for u in assigned_uuids)

        # Decrypt attached secrets and merge with pod env (pod env overrides secret if same key)
        effective_env: dict[str, str] = {}
        for sec_name in json.loads(row["secret_names_json"] or "[]"):
            sec_row = self.db.get_secret(sec_name)
            effective_env[sec_name] = self.secret_box.decrypt(sec_row["encrypted_value"])
        effective_env.update(self.secret_box.unseal_env(row["env_json"]))

        shared_binds: list[VolumeBind] = []
        for v_entry in json.loads(row["volumes_json"] or "[]"):
            vol_row = self.db.get_volume(v_entry["volumeId"])
            shared_binds.append(
                VolumeBind(
                    host_path=vol_row["host_path"],
                    container_path=v_entry["mountPath"],
                    read_only=bool(v_entry.get("readOnly", False)),
                )
            )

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
            env=effective_env,
            ports_spec=json.loads(row["ports_spec_json"] or "[]"),
            port_bind_address=self.config.port_bind_address,
            shared_volumes=shared_binds,
            extra_mounts=self.config.extra_mounts,
            instance_id=self.config.instance_id,
        )

    async def list_pods(self, status: str | None = None) -> list[PodResponse]:
        rows = self.db.list_pods(status=status)
        qpos = self.db.get_queue_positions()
        return [self._row_to_pod(r, queue_position=qpos.get(r["id"])) for r in rows]

    async def get_pod(
        self, pod_id: str, *, include_workspace_size: bool = False
    ) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        ws_size: int | None = None
        if include_workspace_size:
            ws_size = await asyncio.to_thread(
                self.runtime.workspace_size_bytes, row["workspace_path"]
            )
        qpos = self.db.get_queue_positions() if row["status"] == PodStatus.QUEUED.value else {}
        return self._row_to_pod(
            row, workspace_size_bytes=ws_size, queue_position=qpos.get(row["id"])
        )

    async def update_pod(self, pod_id: str, req: UpdatePodRequest) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        pid = row["id"]
        cur_status = PodStatus(row["status"])

        if cur_status in (PodStatus.PROVISIONING, PodStatus.STARTING):
            raise ConflictError(f"Cannot update pod {pid!r} while status is {cur_status.value}")

        resolve_secret_names(
            requested=req.secretNames,
            inherited=json.loads(row["secret_names_json"] or "[]"),
            image_changed=req.image is not None and req.image != row["image"],
        )

        # Determine recreate-required changes vs live-only changes
        recreate_fields: list[str] = []
        updates: dict[str, Any] = {}

        if req.name is not None and req.name != row["name"]:
            updates["name"] = req.name

        if req.clearAutoStop:
            updates["auto_stop_minutes"] = None
            updates["auto_stop_at"] = None
        elif req.autoStopAfterMinutes is not None:
            updates["auto_stop_minutes"] = req.autoStopAfterMinutes
            if cur_status == PodStatus.RUNNING:
                updates["auto_stop_at"] = self._compute_auto_stop_at(req.autoStopAfterMinutes)

        def _mark_recreate(field_name: str, col: str, val: Any) -> None:
            recreate_fields.append(field_name)
            updates[col] = val

        if req.image is not None and req.image != row["image"]:
            _mark_recreate("image", "image", req.image)
        if req.gpuCount is not None and req.gpuCount != row["gpu_count"]:
            _mark_recreate("gpuCount", "gpu_count", req.gpuCount)
        if req.gpuShared is not None and bool(req.gpuShared) != bool(row["gpu_shared"]):
            _mark_recreate("gpuShared", "gpu_shared", 1 if req.gpuShared else 0)
        if req.gpuIds is not None:
            _mark_recreate("gpuIds", "assigned_gpu_ids_json", json.dumps(req.gpuIds))
        if req.command is not None:
            _mark_recreate("command", "command_json", json.dumps(req.command))
        if req.keepAlive is not None and bool(req.keepAlive) != bool(row["keep_alive"]):
            _mark_recreate("keepAlive", "keep_alive", 1 if req.keepAlive else 0)
        if req.env is not None:
            _mark_recreate("env", "env_json", self.secret_box.seal_env(req.env))
        if req.workdir is not None and req.workdir != row["workdir"]:
            _mark_recreate("workdir", "workdir", req.workdir)
        if req.shmSizeMb is not None and req.shmSizeMb != row["shm_size_mb"]:
            _mark_recreate("shmSizeMb", "shm_size_mb", req.shmSizeMb)
        if req.memoryLimitMb is not None and req.memoryLimitMb != row["memory_limit_mb"]:
            _mark_recreate("memoryLimitMb", "memory_limit_mb", req.memoryLimitMb)
        if req.cpuCount is not None and req.cpuCount != row["cpu_count"]:
            _mark_recreate("cpuCount", "cpu_count", req.cpuCount)

        new_enable_ssh = req.enableSsh if req.enableSsh is not None else bool(row["enable_ssh"])
        new_enable_jup = (
            req.enableJupyter if req.enableJupyter is not None else bool(row["enable_jupyter"])
        )
        if req.enableSsh is not None and bool(req.enableSsh) != bool(row["enable_ssh"]):
            _mark_recreate("enableSsh", "enable_ssh", 1 if req.enableSsh else 0)
        if req.sshPublicKey is not None:
            _mark_recreate("sshPublicKey", "ssh_public_key", req.sshPublicKey)
        elif new_enable_ssh and not row["ssh_public_key"]:
            updates["ssh_public_key"] = self._resolve_ssh_public_key(None)
        if req.enableJupyter is not None and bool(req.enableJupyter) != bool(row["enable_jupyter"]):
            _mark_recreate("enableJupyter", "enable_jupyter", 1 if req.enableJupyter else 0)

        if req.ports is not None or req.enableSsh is not None or req.enableJupyter is not None:
            ports_list = (
                list(req.ports)
                if req.ports is not None
                else json.loads(row["ports_spec_json"] or "[]")
            )
            if new_enable_ssh:
                ports_list = _ensure_port(ports_list, 22, "22/tcp")
            if new_enable_jup:
                ports_list = _ensure_port(ports_list, 8888, "8888/http")
            if ports_list != json.loads(row["ports_spec_json"] or "[]"):
                _mark_recreate("ports", "ports_spec_json", json.dumps(ports_list))

        if req.volumes is not None:
            vols_resolved = self._resolve_volumes_for_pod(req.volumes)
            _mark_recreate("volumes", "volumes_json", json.dumps(vols_resolved))

        if req.secretNames is not None:
            validated_secrets = self._validate_secrets_exist(req.secretNames)
            _mark_recreate("secretNames", "secret_names_json", json.dumps(validated_secrets))

        if req.registryId is not None:
            reg_id = self.db.get_registry(req.registryId)["id"] if req.registryId else None
            _mark_recreate("registryId", "registry_id", reg_id)

        # Live-only update or queued pod update (no container yet)
        if not recreate_fields or (cur_status == PodStatus.QUEUED and not row["container_id"]):
            updated = self.db.update_pod(pid, **updates)
            qpos = self.db.get_queue_positions() if cur_status == PodStatus.QUEUED else {}
            return self._row_to_pod(updated, queue_position=qpos.get(pid))

        # Recreate-required changes on a pod with an existing container require explicit consent
        if not req.recreate:
            raise ConflictError(
                f"Updating {recreate_fields} requires recreating the container (container-disk changes "
                f"will be lost; /workspace and shared volumes are preserved). Pass recreate=true to confirm.",
                details={"requiresRecreate": True, "changedFields": recreate_fields},
            )

        was_running = cur_status == PodStatus.RUNNING
        self._lifecycle_busy.add(pid)
        try:
            if row["container_id"]:
                self._require_owned(
                    await asyncio.to_thread(self.runtime.inspect_container, row["container_id"]),
                    pid,
                )
                await asyncio.to_thread(self.runtime.remove_container, row["container_id"], True)
            self.db.interrupt_running_processes(pid)
            self.db.release_gpus_for_pod(pid)

            updates["container_id"] = None
            updates["container_name"] = None
            updates["ports_bound_json"] = "[]"
            updates["access_info_json"] = None
            updates["status"] = PodStatus.EXITED.value
            updates["stopped_at"] = utc_now_iso()
            updated = self.db.update_pod(pid, **updates)
        finally:
            self._lifecycle_busy.discard(pid)

        if req.startAfterUpdate and was_running:
            return await self.start_pod(
                pid,
                StartPodRequest(
                    gpuIds=req.gpuIds,
                    gpuShared=req.gpuShared,
                    recreateIfMissing=True,
                ),
            )
        await self._drain_queue()
        return self._row_to_pod(updated)

    async def start_pod(self, pod_id: str, req: StartPodRequest) -> PodResponse:
        row = self.db.get_pod_by_name_or_id(pod_id)
        pid = row["id"]
        cur_status = PodStatus(row["status"])

        if cur_status == PodStatus.RUNNING:
            return self._row_to_pod(row)
        if cur_status in (PodStatus.PROVISIONING, PodStatus.STARTING):
            raise ConflictError(f"Pod {pid!r} is currently {cur_status.value}")

        effective_shared = req.gpuShared if req.gpuShared is not None else bool(row["gpu_shared"])
        container_id = row["container_id"]
        c_state = (
            await asyncio.to_thread(self.runtime.inspect_container, container_id)
            if container_id
            else None
        )
        self._require_owned(c_state, pid)
        prev_gpu_ids: list[str] = json.loads(row["assigned_gpu_ids_json"] or "[]")

        must_recreate = c_state is None
        if not must_recreate and req.gpuIds is not None and req.gpuIds != prev_gpu_ids:
            must_recreate = True

        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        available_uuids = [g.uuid for g in raw_gpus]

        # Serialize idle-worker preemption + GPU availability check + reservation under `_gpu_alloc_lock`
        async with self._gpu_alloc_lock:
            if int(row["gpu_count"]) > 0:
                target_gpu_ids = (
                    req.gpuIds
                    if req.gpuIds is not None
                    else (prev_gpu_ids if not must_recreate and prev_gpu_ids else None)
                )
                await self.serverless.preempt_idle_workers_if_needed(
                    needed_gpu_count=int(row["gpu_count"]),
                    gpu_shared=effective_shared,
                    available_gpu_uuids=available_uuids,
                    requested_gpu_ids=target_gpu_ids,
                )

            # Check if previously bound GPUs are incompatible with reusing existing container
            if not must_recreate and row["gpu_count"] > 0 and prev_gpu_ids:
                allocs = self.db.get_gpu_allocations()
                prev_blocked = False
                for u in prev_gpu_ids:
                    if u not in available_uuids:
                        prev_blocked = True
                        break
                    others = [
                        (ot, oid, sh)
                        for ot, oid, sh in allocs.get(u, [])
                        if not (ot == "pod" and oid == pid)
                    ]
                    if others and (not effective_shared or any(not sh for _, _, sh in others)):
                        prev_blocked = True
                        break
                if prev_blocked:
                    other_eligible = []
                    for u in available_uuids:
                        others = [
                            (ot, oid, sh)
                            for ot, oid, sh in allocs.get(u, [])
                            if not (ot == "pod" and oid == pid)
                        ]
                        if not others or (effective_shared and all(sh for _, _, sh in others)):
                            other_eligible.append(u)
                    if len(other_eligible) >= row["gpu_count"]:
                        must_recreate = True
                    elif not req.queueIfBusy:
                        raise InsufficientResourcesError(
                            f"Cannot start pod {pid!r}: its GPU(s) are busy and no other GPU is eligible."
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

            assigned_uuids, was_queued = self.db.reserve_gpus_for_existing_pod(
                pod_id=pid,
                gpu_count=row["gpu_count"],
                gpu_shared=effective_shared,
                preferred_gpu_ids=req.gpuIds,
                available_gpu_uuids=available_uuids,
                queue_if_busy=req.queueIfBusy,
                strict_existing_gpus=(not must_recreate),
            )
        if was_queued:
            qpos = self.db.get_queue_positions()
            return self._row_to_pod(self.db.get_pod(pid), queue_position=qpos.get(pid))

        warnings = self._compute_gpu_warnings(
            assigned_uuids, raw_gpus, gpu_shared=effective_shared, pod_id=pid
        )
        self.db.update_pod(pid, warnings_json=json.dumps(warnings))

        self._lifecycle_busy.add(pid)
        try:
            if must_recreate:
                if c_state is not None:
                    await asyncio.to_thread(
                        self.runtime.remove_container, c_state.container_id, True
                    )
                refreshed_row = self.db.get_pod(pid)
                if not await asyncio.to_thread(self.runtime.image_exists, refreshed_row["image"]):
                    auth_cfg = self._resolve_registry_auth(
                        refreshed_row["registry_id"], refreshed_row["image"]
                    )
                    await asyncio.to_thread(
                        self.runtime.pull_image, refreshed_row["image"], None, auth_cfg
                    )
                spec = await self._build_container_spec(refreshed_row)
                state = await asyncio.to_thread(self.runtime.create_and_start_container, spec)
            else:
                assert container_id is not None
                state = await asyncio.to_thread(self.runtime.start_container, container_id)

            updated = await self._finalize_running_or_exited(pid, self.db.get_pod(pid), state)
            return self._row_to_pod(updated)
        except Exception as exc:
            self.db.release_gpus_for_pod(pid)
            self.db.update_pod(pid, status=PodStatus.ERROR.value, error=str(exc))
            await self._drain_queue()
            raise
        finally:
            self._lifecycle_busy.discard(pid)

    async def stop_pod(
        self, pod_id: str, req: StopPodRequest, *, auto_stopped: bool = False
    ) -> PodResponse:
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
                row = self.db.get_pod(pid)

            container_id = row["container_id"]
            exit_code = row["exit_code"]
            stopped_at = row["stopped_at"] or utc_now_iso()

            if container_id:
                self._require_owned(
                    await asyncio.to_thread(self.runtime.inspect_container, container_id), pid
                )
                state = await asyncio.to_thread(
                    self.runtime.stop_container, container_id, req.timeoutSeconds
                )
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
                queued_at=None,
                exit_code=exit_code,
                stopped_at=stopped_at,
                ports_bound_json="[]",
                access_info_json=None,
                auto_stop_at=None,
                auto_stopped=1 if auto_stopped else 0,
            )
        finally:
            self._lifecycle_busy.discard(pid)

        await self._drain_queue()
        return self._row_to_pod(updated)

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
                self._require_owned(
                    await asyncio.to_thread(self.runtime.inspect_container, container_id), pid
                )
                deleted_container = await asyncio.to_thread(
                    self.runtime.remove_container, container_id, True
                )

            interrupted = self.db.interrupt_running_processes(pid)
            released_gpus = self.db.release_gpus_for_pod(pid)

            deleted_ws, removed_bytes = await asyncio.to_thread(
                self.runtime.cleanup_workspace, row["workspace_path"]
            )

            self.db.delete_pod_record(pid)
        finally:
            self._lifecycle_busy.discard(pid)

        await self._drain_queue()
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

    async def _drain_queue(self) -> None:
        """Promote any queued pods whose GPU requirements can now be satisfied, then wake serverless autoscaler."""
        raw_gpus = await asyncio.to_thread(self.gpu_provider.list_gpus)
        available_uuids = [g.uuid for g in raw_gpus]
        claimed = self.db.claim_ready_queued_pods(available_uuids)
        for row in claimed:
            pid = row["id"]
            assigned_uuids = json.loads(row["assigned_gpu_ids_json"] or "[]")
            warnings = self._compute_gpu_warnings(
                assigned_uuids,
                raw_gpus,
                gpu_shared=bool(row["gpu_shared"]),
                pod_id=pid,
            )
            if warnings:
                self.db.update_pod(pid, warnings_json=json.dumps(warnings))
            if row["container_id"]:
                task = asyncio.create_task(self._start_claimed_existing_pod(pid))
                self._bg_tasks[pid] = task
                task.add_done_callback(lambda _t, p=pid: self._bg_tasks.pop(p, None))
            else:
                self._spawn_provision_task(pid)
        # Wake serverless autoscaler so endpoints can claim newly freed GPUs too
        asyncio.create_task(self.serverless.autoscale_once())

    async def _start_claimed_existing_pod(self, pod_id: str) -> None:
        try:
            row = self.db.get_pod_or_none(pod_id)
            if row is None:
                return
            cid = row["container_id"]
            c_state = (
                await asyncio.to_thread(self.runtime.inspect_container, cid) if cid else None
            )
            self._require_owned(c_state, pod_id)
            if c_state is not None:
                state = await asyncio.to_thread(self.runtime.start_container, cid)
            else:
                spec = await self._build_container_spec(row)
                state = await asyncio.to_thread(self.runtime.create_and_start_container, spec)
            await self._finalize_running_or_exited(pod_id, self.db.get_pod(pod_id), state)
        except Exception as exc:
            logger.exception("Failed starting queued pod %s: %s", pod_id, exc)
            if self.db.get_pod_or_none(pod_id) is not None:
                self.db.release_gpus_for_pod(pod_id)
                self.db.update_pod(pod_id, status=PodStatus.ERROR.value, error=str(exc))
                await self._drain_queue()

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
    # Templates
    # ------------------------------------------------------------------

    async def create_template(self, req: CreateTemplateRequest) -> TemplateResponse:
        reg_id = self.db.get_registry(req.registryId)["id"] if req.registryId else None
        secret_names = self._validate_secrets_exist(req.secretNames)
        template_id = f"tmpl-{uuid.uuid4().hex[:10]}"
        row = self.db.create_template(
            template_id=template_id,
            name=req.name,
            description=req.description,
            image=req.image,
            gpu_count=req.gpuCount,
            gpu_shared=req.gpuShared,
            command=req.command,
            keep_alive=req.keepAlive,
            env_json=self.secret_box.seal_env(req.env),
            ports_spec=req.ports,
            shm_size_mb=req.shmSizeMb,
            memory_limit_mb=req.memoryLimitMb,
            cpu_count=req.cpuCount,
            workdir=req.workdir,
            auto_stop_minutes=req.autoStopAfterMinutes,
            enable_ssh=req.enableSsh,
            enable_jupyter=req.enableJupyter,
            secret_names=secret_names,
            registry_id=reg_id,
        )
        return self._row_to_template(row)

    async def list_templates(self) -> list[TemplateResponse]:
        return [self._row_to_template(r) for r in self.db.list_templates()]

    async def get_template(self, identifier: str) -> TemplateResponse:
        return self._row_to_template(self.db.get_template(identifier))

    async def delete_template(self, identifier: str) -> dict[str, Any]:
        row = self.db.delete_template(identifier)
        return {"templateId": row["id"], "name": row["name"], "deleted": True}

    # ------------------------------------------------------------------
    # Shared Volumes
    # ------------------------------------------------------------------

    async def create_volume(self, req: CreateVolumeRequest) -> VolumeResponse:
        volume_id = f"vol-{uuid.uuid4().hex[:10]}"
        host_path = self.config.volumes_dir / volume_id
        host_path.mkdir(parents=True, exist_ok=True)
        os.chmod(host_path, 0o777)
        row = self.db.create_volume(
            volume_id=volume_id,
            name=req.name,
            description=req.description,
            host_path=str(host_path),
        )
        return self._row_to_volume(row)

    async def list_volumes(self) -> list[VolumeResponse]:
        return [self._row_to_volume(r) for r in self.db.list_volumes()]

    async def get_volume(
        self, identifier: str, *, include_size: bool = False
    ) -> VolumeResponse:
        row = self.db.get_volume(identifier)
        size: int | None = None
        if include_size:
            size = await asyncio.to_thread(
                self.runtime.workspace_size_bytes, row["host_path"]
            )
        return self._row_to_volume(row, size_bytes=size)

    async def delete_volume(self, identifier: str) -> DeleteVolumeResponse:
        row = self.db.get_volume(identifier)
        attached_pods = self.db.pods_referencing_volume(row["id"])
        attached_eps = self.db.endpoints_referencing_volume(row["id"])
        if attached_pods or attached_eps:
            raise ConflictError(
                f"Volume {row['name']!r} ({row['id']}) is still referenced by "
                f"pods={attached_pods}, endpoints={attached_eps}. Delete or update them first.",
                details={"attachedPodIds": attached_pods, "attachedEndpointIds": attached_eps},
            )
        deleted_dir, removed_bytes = await asyncio.to_thread(
            self.runtime.cleanup_workspace, row["host_path"]
        )
        self.db.delete_volume_record(row["id"])
        return DeleteVolumeResponse(
            volumeId=row["id"],
            name=row["name"],
            deletedDirectory=deleted_dir,
            hostPath=row["host_path"],
            removedBytes=removed_bytes,
        )

    # ------------------------------------------------------------------
    # Secrets
    # ------------------------------------------------------------------

    async def create_secret(self, req: CreateSecretRequest) -> SecretMetadataResponse:
        encrypted = self.secret_box.encrypt(req.value)
        row = self.db.upsert_secret(
            name=req.name, encrypted_value=encrypted, description=req.description
        )
        return SecretMetadataResponse(
            name=row["name"],
            description=row["description"],
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )

    async def list_secrets(self) -> list[SecretMetadataResponse]:
        return [
            SecretMetadataResponse(
                name=r["name"],
                description=r["description"],
                createdAt=r["created_at"],
                updatedAt=r["updated_at"],
            )
            for r in self.db.list_secrets()
        ]

    async def delete_secret(self, name: str) -> dict[str, Any]:
        self.db.get_secret(name)
        eps = self.db.endpoints_referencing_secret(name)
        if eps:
            raise ConflictError(
                f"Secret {name!r} is still referenced by endpoint(s): {eps}. Update or delete those endpoints first.",
                details={"attachedEndpointIds": eps},
            )
        self.db.delete_secret(name)
        return {"name": name, "deleted": True}

    # ------------------------------------------------------------------
    # Private Registries
    # ------------------------------------------------------------------

    async def create_registry(
        self, req: CreateRegistryRequest
    ) -> RegistryMetadataResponse:
        registry_id = f"reg-{uuid.uuid4().hex[:10]}"
        encrypted_pw = self.secret_box.encrypt(req.password)
        row = self.db.create_registry(
            registry_id=registry_id,
            name=req.name,
            server=req.server,
            username=req.username,
            encrypted_password=encrypted_pw,
        )
        return self._row_to_registry(row)

    async def list_registries(self) -> list[RegistryMetadataResponse]:
        return [self._row_to_registry(r) for r in self.db.list_registries()]

    async def delete_registry(self, identifier: str) -> dict[str, Any]:
        row = self.db.get_registry(identifier)
        eps = self.db.endpoints_referencing_registry(row["id"])
        if eps:
            raise ConflictError(
                f"Registry {row['name']!r} ({row['id']}) is still referenced by endpoint(s): {eps}. Update or delete those endpoints first.",
                details={"attachedEndpointIds": eps},
            )
        self.db.delete_registry(row["id"])
        return {"registryId": row["id"], "name": row["name"], "deleted": True}

    # ------------------------------------------------------------------
    # Reconciler + Timed Auto-Stop + Queue Drain
    # ------------------------------------------------------------------

    async def reconcile_once(self, *, is_startup: bool = False) -> None:
        """Serialized reconciliation of pods, auto-stop, and GPU queue (workers handled by ServerlessManager)."""
        async with self._reconcile_lock:
            await self._reconcile_once_locked(is_startup=is_startup)

    async def _reconcile_once_locked(self, *, is_startup: bool = False) -> None:
        try:
            managed = await asyncio.to_thread(self.runtime.list_managed_containers)
        except Exception as exc:
            logger.warning("Reconciler could not list Docker containers: %s", exc)
            return

        # Filter strictly to pod containers (worker containers have pod_id=None)
        pod_containers = [c for c in managed if c.pod_id]
        by_cid = {c.container_id: c for c in pod_containers}
        by_pod_id = {
            c.pod_id: c for c in pod_containers if c.instance_id == self.config.instance_id
        }

        now = datetime.now(UTC)
        pods_to_auto_stop: list[str] = []
        gpus_freed = False

        pods = self.db.list_pods()
        known_pod_ids = {r["id"] for r in pods}

        # Sweep any orphaned pod containers belonging to THIS rigpod instance
        # (scoped by instance_id so multiple rigpod instances or test runs on the
        # same Docker daemon never remove each other's containers).
        for c in pod_containers:
            if (
                c.pod_id
                and c.instance_id == self.config.instance_id
                and c.pod_id not in known_pod_ids
                and c.pod_id not in self._lifecycle_busy
                and c.pod_id not in self._bg_tasks
            ):
                logger.warning(
                    "Sweeping orphaned pod container %s (pod_id=%s not in DB)",
                    c.container_id,
                    c.pod_id,
                )
                try:
                    await asyncio.to_thread(self.runtime.remove_container, c.container_id, True)
                except Exception as exc:
                    logger.warning("Failed sweeping orphan pod container %s: %s", c.container_id, exc)

        for row in pods:
            pid = row["id"]
            status = PodStatus(row["status"])
            cid = row["container_id"]
            c_state = by_cid.get(cid) if cid else by_pod_id.get(pid)

            if pid in self._lifecycle_busy or (
                pid in self._bg_tasks and not self._bg_tasks[pid].done()
            ):
                continue

            if status == PodStatus.QUEUED:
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
                    self.db.interrupt_running_processes(pid)
                    if self.db.release_gpus_for_pod(pid):
                        gpus_freed = True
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
                    self.db.interrupt_running_processes(pid)
                    if self.db.release_gpus_for_pod(pid):
                        gpus_freed = True
                    self.db.update_pod(
                        pid,
                        status=PodStatus.EXITED.value,
                        container_id=None,
                        ports_bound_json="[]",
                        access_info_json=None,
                        auto_stop_at=None,
                        error="Container was removed outside rigpod",
                        stopped_at=utc_now_iso(),
                    )
                elif not c_state.running:
                    self.db.interrupt_running_processes(pid)
                    if self.db.release_gpus_for_pod(pid):
                        gpus_freed = True
                    err_msg = (
                        "Container killed by OOM" if c_state.oom_killed else c_state.error
                    )
                    self.db.update_pod(
                        pid,
                        status=PodStatus.EXITED.value,
                        exit_code=c_state.exit_code,
                        ports_bound_json="[]",
                        access_info_json=None,
                        auto_stop_at=None,
                        stopped_at=c_state.finished_at or utc_now_iso(),
                        error=err_msg,
                    )
                else:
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
                    auto_stop_dt = _parse_iso(row["auto_stop_at"])
                    if auto_stop_dt is not None and now >= auto_stop_dt:
                        pods_to_auto_stop.append(pid)
                continue

            if status in (PodStatus.EXITED, PodStatus.ERROR):
                if c_state is None and cid is not None:
                    self.db.update_pod(pid, container_id=None)
                self.db.interrupt_running_processes(pid)
                if self.db.release_gpus_for_pod(pid):
                    gpus_freed = True

        # Enforce timed auto-stop
        for pid in pods_to_auto_stop:
            try:
                logger.info("Auto-stopping pod %s (autoStopAt reached)", pid)
                await self.stop_pod(pid, StopPodRequest(), auto_stopped=True)
                gpus_freed = True
            except Exception as exc:
                logger.warning("Failed auto-stopping pod %s: %s", pid, exc)

        # Drain queued pods if GPUs freed or on startup/periodic check
        if gpus_freed or any(p["status"] == PodStatus.QUEUED.value for p in pods):
            await self._drain_queue()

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
        if ev.instance_id is not None and ev.instance_id != self.config.instance_id:
            return
        if ev.action in ("die", "stop", "destroy", "oom", "start"):
            if ev.worker_id:
                asyncio.run_coroutine_threadsafe(self.serverless.autoscale_once(), self._loop)
            else:
                asyncio.run_coroutine_threadsafe(self.reconcile_once(is_startup=False), self._loop)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _row_to_pod(
        self,
        row: dict[str, Any],
        *,
        workspace_size_bytes: int | None = None,
        queue_position: int | None = None,
    ) -> PodResponse:
        pull_prog = (
            PullProgress.model_validate_json(row["pull_progress_json"])
            if row["pull_progress_json"]
            else None
        )
        ports_raw = json.loads(row["ports_bound_json"] or "[]")
        ports = [PortMapping.model_validate(p) for p in ports_raw]
        env_raw = self.secret_box.unseal_env_for_display(row["env_json"])
        secret_names: list[str] = json.loads(row["secret_names_json"] or "[]")
        redacted = redact_env(env_raw)
        for sn in secret_names:
            redacted.setdefault(sn, "***REDACTED***")
        vols = [
            VolumeMountSpec.model_validate(v)
            for v in json.loads(row["volumes_json"] or "[]")
        ]
        access_info = (
            PodAccessInfo.model_validate_json(row["access_info_json"])
            if row["access_info_json"]
            else None
        )
        gpu_h = row["gpu_healthy"]
        return PodResponse(
            podId=row["id"],
            name=row["name"],
            image=row["image"],
            status=PodStatus(row["status"]),
            gpuCount=row["gpu_count"],
            gpuShared=bool(row["gpu_shared"]),
            assignedGpuIds=json.loads(row["assigned_gpu_ids_json"] or "[]"),
            gpuHealthy=(bool(gpu_h) if gpu_h is not None else None),
            gpuHealthDetail=row["gpu_health_detail"],
            queuePosition=queue_position,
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
            env=redacted,
            secretNames=secret_names,
            volumes=vols,
            registryId=row["registry_id"],
            templateId=row["template_id"],
            ports=ports,
            enableSsh=bool(row["enable_ssh"]),
            enableJupyter=bool(row["enable_jupyter"]),
            accessInfo=access_info,
            autoStopAfterMinutes=row["auto_stop_minutes"],
            autoStopAt=row["auto_stop_at"],
            autoStopped=bool(row["auto_stopped"]),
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

    def _row_to_template(self, row: dict[str, Any]) -> TemplateResponse:
        return TemplateResponse(
            templateId=row["id"],
            name=row["name"],
            description=row["description"],
            image=row["image"],
            gpuCount=row["gpu_count"],
            gpuShared=bool(row["gpu_shared"]),
            command=json.loads(row["command_json"]) if row["command_json"] else None,
            keepAlive=bool(row["keep_alive"]),
            env=redact_env(self.secret_box.unseal_env_for_display(row["env_json"])),
            ports=json.loads(row["ports_spec_json"] or "[]"),
            shmSizeMb=row["shm_size_mb"],
            memoryLimitMb=row["memory_limit_mb"],
            cpuCount=row["cpu_count"],
            workdir=row["workdir"],
            autoStopAfterMinutes=row["auto_stop_minutes"],
            enableSsh=bool(row["enable_ssh"]),
            enableJupyter=bool(row["enable_jupyter"]),
            secretNames=json.loads(row["secret_names_json"] or "[]"),
            registryId=row["registry_id"],
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )

    def _row_to_volume(
        self, row: dict[str, Any], *, size_bytes: int | None = None
    ) -> VolumeResponse:
        return VolumeResponse(
            volumeId=row["id"],
            name=row["name"],
            description=row["description"],
            hostPath=row["host_path"],
            sizeBytes=size_bytes,
            attachedPodIds=self.db.pods_referencing_volume(row["id"]),
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )

    @staticmethod
    def _row_to_registry(row: dict[str, Any]) -> RegistryMetadataResponse:
        return RegistryMetadataResponse(
            registryId=row["id"],
            name=row["name"],
            server=row["server"],
            username=row["username"],
            createdAt=row["created_at"],
            updatedAt=row["updated_at"],
        )
