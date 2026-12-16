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
    CapacityResponse,
    CreatePodRequest,
    DeletePodResponse,
    ExecPodRequest,
    ExecPodResponse,
    PodLogsResponse,
    PodResponse,
    ProcessResponse,
    StartPodRequest,
    StartProcessRequest,
    StopPodRequest,
    StopProcessRequest,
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
