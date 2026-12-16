"""FastAPI ASGI application served exclusively over a private Unix domain socket."""

from __future__ import annotations

import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from rigpod import __version__
from rigpod.config import RigpodConfig
from rigpod.db import StateDB
from rigpod.errors import RigpodError
from rigpod.gpu import NvmlGpuProvider
from rigpod.models import (
    CancelJobResponse,
    CapacityResponse,
    CreateEndpointRequest,
    CreatePodRequest,
    CreateRegistryRequest,
    CreateSecretRequest,
    CreateTemplateRequest,
    CreateVolumeRequest,
    DeletePodResponse,
    DeleteVolumeResponse,
    EndpointResponse,
    ExecPodRequest,
    ExecPodResponse,
    JobResponse,
    PodLogsResponse,
    PodResponse,
    ProcessResponse,
    PurgeQueueResponse,
    RegistryMetadataResponse,
    RunJobRequest,
    SecretMetadataResponse,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
    TemplateResponse,
    UpdateEndpointRequest,
    UpdatePodRequest,
    VolumeResponse,
)
from rigpod.runtime.docker_rt import DockerRuntime
from rigpod.service import RigpodService


def create_app(service: RigpodService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(
        title="rigpod",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )

    @app.exception_handler(RigpodError)
    async def _handle_rigpod_error(_req: Request, exc: RigpodError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/capacity", response_model=CapacityResponse)
    async def get_capacity() -> CapacityResponse:
        return await service.get_capacity()

    @app.post("/v1/pods", response_model=PodResponse, status_code=201)
    async def create_pod(req: CreatePodRequest) -> PodResponse:
        return await service.create_pod(req)

    @app.get("/v1/pods", response_model=list[PodResponse])
    async def list_pods(status: str | None = Query(default=None)) -> list[PodResponse]:
        return await service.list_pods(status=status)

    @app.get("/v1/pods/{pod_id}", response_model=PodResponse)
    async def get_pod(
        pod_id: str, includeWorkspaceSize: bool = Query(default=False)
    ) -> PodResponse:
        return await service.get_pod(pod_id, include_workspace_size=includeWorkspaceSize)

    @app.patch("/v1/pods/{pod_id}", response_model=PodResponse)
    async def update_pod(pod_id: str, req: UpdatePodRequest) -> PodResponse:
        return await service.update_pod(pod_id, req)

    @app.post("/v1/pods/{pod_id}/start", response_model=PodResponse)
    async def start_pod(pod_id: str, req: StartPodRequest | None = None) -> PodResponse:
        return await service.start_pod(pod_id, req or StartPodRequest())

    @app.post("/v1/pods/{pod_id}/stop", response_model=PodResponse)
    async def stop_pod(pod_id: str, req: StopPodRequest | None = None) -> PodResponse:
        return await service.stop_pod(pod_id, req or StopPodRequest())

    @app.delete("/v1/pods/{pod_id}", response_model=DeletePodResponse)
    async def delete_pod(pod_id: str) -> DeletePodResponse:
        return await service.delete_pod(pod_id)

    @app.post("/v1/pods/{pod_id}/exec", response_model=ExecPodResponse)
    async def exec_pod(pod_id: str, req: ExecPodRequest) -> ExecPodResponse:
        return await service.exec_pod(pod_id, req)

    @app.get("/v1/pods/{pod_id}/logs", response_model=PodLogsResponse)
    async def stream_pod_logs(
        pod_id: str,
        tail: int = Query(default=200, ge=1, le=2000),
        since: str | None = Query(default=None),
        maxBytes: int = Query(default=65536, ge=1024, le=262144),
    ) -> PodLogsResponse:
        return await service.stream_pod_logs(
            pod_id, tail=tail, since=since, max_bytes=maxBytes
        )

    @app.post("/v1/pods/{pod_id}/processes", response_model=ProcessResponse, status_code=201)
    async def start_process(pod_id: str, req: StartProcessRequest) -> ProcessResponse:
        return await service.start_process(pod_id, req)

    @app.get("/v1/pods/{pod_id}/processes", response_model=list[ProcessResponse])
    async def list_processes(pod_id: str) -> list[ProcessResponse]:
        return await service.list_processes(pod_id)

    @app.get("/v1/pods/{pod_id}/processes/{process_id}", response_model=ProcessResponse)
    async def get_process(
        pod_id: str,
        process_id: str,
        tailLines: int = Query(default=100, ge=0, le=2000),
        maxBytes: int = Query(default=32768, ge=0, le=262144),
    ) -> ProcessResponse:
        return await service.get_process(
            pod_id, process_id, tail_lines=tailLines, max_bytes=maxBytes
        )

    @app.post(
        "/v1/pods/{pod_id}/processes/{process_id}/stop",
        response_model=ProcessResponse,
    )
    async def stop_process(
        pod_id: str,
        process_id: str,
        req: StopProcessRequest | None = None,
    ) -> ProcessResponse:
        return await service.stop_process(pod_id, process_id, req or StopProcessRequest())

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------

    @app.post("/v1/templates", response_model=TemplateResponse, status_code=201)
    async def create_template(req: CreateTemplateRequest) -> TemplateResponse:
        return await service.create_template(req)

    @app.get("/v1/templates", response_model=list[TemplateResponse])
    async def list_templates() -> list[TemplateResponse]:
        return await service.list_templates()

    @app.get("/v1/templates/{template_id}", response_model=TemplateResponse)
    async def get_template(template_id: str) -> TemplateResponse:
        return await service.get_template(template_id)

    @app.delete("/v1/templates/{template_id}")
    async def delete_template(template_id: str) -> dict[str, object]:
        return await service.delete_template(template_id)

    # ------------------------------------------------------------------
    # Shared Volumes
    # ------------------------------------------------------------------

    @app.post("/v1/volumes", response_model=VolumeResponse, status_code=201)
    async def create_volume(req: CreateVolumeRequest) -> VolumeResponse:
        return await service.create_volume(req)

    @app.get("/v1/volumes", response_model=list[VolumeResponse])
    async def list_volumes() -> list[VolumeResponse]:
        return await service.list_volumes()

    @app.get("/v1/volumes/{volume_id}", response_model=VolumeResponse)
    async def get_volume(
        volume_id: str, includeSize: bool = Query(default=False)
    ) -> VolumeResponse:
        return await service.get_volume(volume_id, include_size=includeSize)

    @app.delete("/v1/volumes/{volume_id}", response_model=DeleteVolumeResponse)
    async def delete_volume(volume_id: str) -> DeleteVolumeResponse:
        return await service.delete_volume(volume_id)

    # ------------------------------------------------------------------
    # Secrets (values never returned)
    # ------------------------------------------------------------------

    @app.post("/v1/secrets", response_model=SecretMetadataResponse, status_code=201)
    async def create_secret(req: CreateSecretRequest) -> SecretMetadataResponse:
        return await service.create_secret(req)

    @app.get("/v1/secrets", response_model=list[SecretMetadataResponse])
    async def list_secrets() -> list[SecretMetadataResponse]:
        return await service.list_secrets()

    @app.delete("/v1/secrets/{name}")
    async def delete_secret(name: str) -> dict[str, object]:
        return await service.delete_secret(name)

    # ------------------------------------------------------------------
    # Private Container Registries (passwords never returned)
    # ------------------------------------------------------------------

    @app.post("/v1/registries", response_model=RegistryMetadataResponse, status_code=201)
    async def create_registry(req: CreateRegistryRequest) -> RegistryMetadataResponse:
        return await service.create_registry(req)

    @app.get("/v1/registries", response_model=list[RegistryMetadataResponse])
    async def list_registries() -> list[RegistryMetadataResponse]:
        return await service.list_registries()

    @app.delete("/v1/registries/{registry_id}")
    async def delete_registry(registry_id: str) -> dict[str, object]:
        return await service.delete_registry(registry_id)

    # ------------------------------------------------------------------
    # Step 4: Serverless Endpoints & Jobs
    # ------------------------------------------------------------------

    @app.post("/v1/endpoints", response_model=EndpointResponse, status_code=201)
    async def create_endpoint(req: CreateEndpointRequest) -> EndpointResponse:
        return await service.serverless.create_endpoint(req)

    @app.get("/v1/endpoints", response_model=list[EndpointResponse])
    async def list_endpoints() -> list[EndpointResponse]:
        return await service.serverless.list_endpoints()

    @app.get("/v1/endpoints/{endpoint_id}", response_model=EndpointResponse)
    async def get_endpoint(endpoint_id: str) -> EndpointResponse:
        return await service.serverless.get_endpoint(endpoint_id)

    @app.patch("/v1/endpoints/{endpoint_id}", response_model=EndpointResponse)
    async def update_endpoint(
        endpoint_id: str, req: UpdateEndpointRequest
    ) -> EndpointResponse:
        return await service.serverless.update_endpoint(endpoint_id, req)

    @app.delete("/v1/endpoints/{endpoint_id}")
    async def delete_endpoint(endpoint_id: str) -> dict[str, object]:
        return await service.serverless.delete_endpoint(endpoint_id)

    @app.post("/v1/endpoints/{endpoint_id}/run", response_model=JobResponse, status_code=201)
    async def run_job(endpoint_id: str, req: RunJobRequest) -> JobResponse:
        return await service.serverless.run_job(endpoint_id, req)

    @app.get("/v1/endpoints/{endpoint_id}/jobs", response_model=list[JobResponse])
    async def list_jobs(
        endpoint_id: str,
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[JobResponse]:
        return await service.serverless.list_jobs(endpoint_id, status=status, limit=limit)

    @app.get("/v1/endpoints/{endpoint_id}/jobs/{job_id}", response_model=JobResponse)
    async def get_job(
        endpoint_id: str,
        job_id: str,
        sinceSeq: int | None = Query(default=None, ge=0),
        maxOutputChars: int | None = Query(default=None, ge=256),
    ) -> JobResponse:
        return await service.serverless.get_job(
            endpoint_id, job_id, since_seq=sinceSeq, max_output_chars=maxOutputChars
        )

    @app.post(
        "/v1/endpoints/{endpoint_id}/jobs/{job_id}/cancel",
        response_model=CancelJobResponse,
    )
    async def cancel_job(endpoint_id: str, job_id: str) -> CancelJobResponse:
        return await service.serverless.cancel_job(endpoint_id, job_id)

    @app.post("/v1/endpoints/{endpoint_id}/purge-queue", response_model=PurgeQueueResponse)
    async def purge_endpoint_queue(endpoint_id: str) -> PurgeQueueResponse:
        return await service.serverless.purge_endpoint_queue(endpoint_id)

    return app


def bind_private_unix_socket(socket_path: Path) -> socket.socket:
    """Bind a Unix domain socket with mode 0600 in a 0700 directory (no race window)."""
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(socket_path.parent, 0o700)

    if socket_path.exists():
        # Verify no active rigpod service is already listening on this socket
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(socket_path))
            probe.close()
            raise RuntimeError(
                f"Another rigpod service is already listening on {socket_path}"
            )
        except ConnectionRefusedError:
            socket_path.unlink(missing_ok=True)
        except OSError:
            socket_path.unlink(missing_ok=True)
        finally:
            try:
                probe.close()
            except Exception:
                pass

    old_umask = os.umask(0o177)
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(socket_path))
        sock.listen(128)
    finally:
        os.umask(old_umask)
    os.chmod(socket_path, 0o600)
    return sock


def run_server(config: RigpodConfig, *, log_level: str = "info") -> None:
    """Run the rigpod service on its private Unix socket."""
    config.ensure_dirs()
    db = StateDB(config.db_path)
    runtime = DockerRuntime(helper_image=config.helper_image, ssh_host=config.ssh_host)
    gpu_provider = NvmlGpuProvider()
    service = RigpodService(config=config, db=db, runtime=runtime, gpu_provider=gpu_provider)
    app = create_app(service)

    sock = bind_private_unix_socket(config.socket_path)
    uv_config = uvicorn.Config(
        app,
        fd=sock.fileno(),
        log_level=log_level,
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    try:
        server.run(sockets=[sock])
    finally:
        db.close()
        try:
            sock.close()
        except Exception:
            pass
        config.socket_path.unlink(missing_ok=True)
