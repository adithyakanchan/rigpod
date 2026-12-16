"""Dedicated isolated ASGI callback server for `sdk`-mode serverless workers.

Binds strictly to the rigpod-managed Docker bridge gateway IP (never 0.0.0.0),
exposes ZERO management routes, authenticates every request with constant-time
per-worker token + endpoint/worker scope + peer IP checks, and enforces streaming
request body size limits before buffering.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse

from rigpod.errors import RigpodError
from rigpod.models import WorkerStatus
from rigpod.serverless import ServerlessManager

logger = logging.getLogger(__name__)


async def _read_bounded_body(request: Request, max_bytes: int) -> tuple[bytes | None, bool]:
    """Stream request body enforcing max_bytes BEFORE buffering. Returns (data, exceeded)."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None, True
        chunks.append(chunk)
    return b"".join(chunks), False


def create_worker_callback_app(
    serverless: ServerlessManager,
    *,
    max_payload_bytes: int = 10 * 1024 * 1024,
    enforce_peer_ip: bool = True,
    long_poll_timeout_seconds: float = 15.0,
    stop_poll_timeout_seconds: float = 20.0,
) -> FastAPI:
    app = FastAPI(title="rigpod-worker-callback", docs_url=None, redoc_url=None)

    async def _auth(
        request: Request, endpoint_id: str, worker_id: str
    ) -> tuple[dict[str, Any] | None, Response | None]:
        auth_hdr = request.headers.get("authorization")
        peer_ip = request.client.host if request.client else None
        deadline = time.monotonic() + 5.0
        while True:
            wrow, code, detail = serverless.verify_worker_auth(
                endpoint_id=endpoint_id,
                worker_id=worker_id,
                auth_header=auth_hdr,
                peer_ip=peer_ip,
                enforce_peer_ip=enforce_peer_ip,
            )
            # 429: valid token, but the container's address is not recorded yet.
            if code != 429 or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.1)
        if wrow is None:
            if code == 401:
                # Delay 401 slightly to prevent revoked/stale worker hot loops
                await asyncio.sleep(0.5)
            return None, JSONResponse(status_code=code, content={"error": detail})
        return wrow, None

    @app.get("/worker/health")
    async def worker_health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/worker/v2/{endpoint_id}/job-take/{worker_id}")
    async def job_take(
        request: Request,
        endpoint_id: str,
        worker_id: str,
        job_in_progress: str | None = Query(default=None),
    ) -> Response:
        wrow, err = await _auth(request, endpoint_id, worker_id)
        if err is not None:
            return err
        assert wrow is not None

        # If worker reports job_in_progress=0, clear any lingering STOPPING leases
        if job_in_progress == "0":
            serverless.db.clear_stopping_attempts_not_in(worker_id, set())

        # First authenticated job-take confirms worker readiness
        serverless.mark_worker_ready_on_job_take(endpoint_id, worker_id)

        # Returning 429 to DRAINING/STOPPED workers triggers the SDK's 5s backoff
        # instead of a ~9,000 req/s hot loop on 204!
        if wrow["status"] in (
            WorkerStatus.DRAINING.value,
            WorkerStatus.STOPPED.value,
            WorkerStatus.ERROR.value,
        ):
            return Response(status_code=429)

        if serverless.should_worker_yield_to_older_waiter(endpoint_id, wrow):
            serverless.db.update_worker(worker_id, status=WorkerStatus.DRAINING.value)
            return Response(status_code=429)

        ep_ev = serverless._get_endpoint_event(endpoint_id)
        deadline = time.monotonic() + long_poll_timeout_seconds

        while True:
            if await request.is_disconnected():
                return Response(status_code=204)

            # Re-verify worker state inside transaction before claiming
            cur_w = serverless.db.get_worker(worker_id)
            if cur_w is None or cur_w["status"] in (
                WorkerStatus.DRAINING.value,
                WorkerStatus.STOPPED.value,
                WorkerStatus.ERROR.value,
            ):
                return Response(status_code=429)

            claimed = serverless.db.claim_next_job_for_worker(
                endpoint_id=endpoint_id, worker_id=worker_id, max_concurrency=1
            )
            if claimed is not None:
                job_row, att_row = claimed
                return JSONResponse(
                    status_code=200,
                    content={
                        "id": att_row["id"],  # Attempt-scoped SDK ID!
                        "input": json.loads(job_row["input_json"] or "{}"),
                    },
                )

            rem = deadline - time.monotonic()
            if rem <= 0 or serverless._shutdown_event.is_set():
                return Response(status_code=204)

            ep_ev.clear()
            try:
                await asyncio.wait_for(ep_ev.wait(), timeout=min(rem, 1.0))
            except TimeoutError:
                pass

    @app.get("/worker/v2/{endpoint_id}/job-stop/{worker_id}")
    async def job_stop(
        request: Request, endpoint_id: str, worker_id: str
    ) -> Response:
        wrow, err = await _auth(request, endpoint_id, worker_id)
        if err is not None:
            return err
        assert wrow is not None

        stop_ev = serverless._get_worker_stop_event(worker_id)
        deadline = time.monotonic() + stop_poll_timeout_seconds

        while True:
            if await request.is_disconnected():
                return Response(status_code=204)
            due_ids = serverless.db.get_stopping_attempts_due(
                worker_id, redeliver_after_seconds=5.0
            )
            if due_ids:
                return JSONResponse(status_code=200, content={"jobsToStop": due_ids})

            rem = deadline - time.monotonic()
            if rem <= 0 or serverless._shutdown_event.is_set():
                return Response(status_code=204)

            stop_ev.clear()
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=min(rem, 1.0))
            except TimeoutError:
                pass

    @app.post("/worker/v2/{endpoint_id}/job-done/{worker_id}/{attempt_id}")
    async def job_done(
        request: Request,
        endpoint_id: str,
        worker_id: str,
        attempt_id: str,
        isStream: str | None = Query(default="false"),
    ) -> Response:
        wrow, err = await _auth(request, endpoint_id, worker_id)
        if err is not None:
            return err
        assert wrow is not None

        ep = serverless.db.get_endpoint_or_none(endpoint_id)
        res_ttl = int(ep["result_ttl_seconds"]) if ep else 3600

        raw, exceeded = await _read_bounded_body(request, max_payload_bytes)
        if exceeded or raw is None:
            # Fail the job & clear lease server-side since SDK only logs 413 and moves on
            _, job_row = serverless.db.complete_job_attempt(
                attempt_id=attempt_id,
                worker_id=worker_id,
                output_json=None,
                error=f"Worker output exceeded maximum allowed size ({max_payload_bytes} bytes)",
                result_ttl_seconds=res_ttl,
            )
            if job_row:
                serverless.notify_job_done(job_row["id"])
            return JSONResponse(status_code=413, content={"error": "Payload too large"})

        try:
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON payload must be an object")
        except Exception as exc:
            _, job_row = serverless.db.complete_job_attempt(
                attempt_id=attempt_id,
                worker_id=worker_id,
                output_json=None,
                error=f"Worker returned malformed JSON: {exc}",
                result_ttl_seconds=res_ttl,
            )
            if job_row:
                serverless.notify_job_done(job_row["id"])
            return JSONResponse(status_code=400, content={"error": "Malformed JSON payload"})

        # Honor stopPod even on already-terminal jobs (matches SDK refresh_worker contract)
        should_stop_pod = bool(payload.get("stopPod"))

        # Progress update (`status == "IN_PROGRESS"`) must NOT complete the job
        if payload.get("status") == "IN_PROGRESS":
            prog_json = json.dumps(payload.get("output"), ensure_ascii=False)
            ok, reason = serverless.db.update_job_progress(
                attempt_id=attempt_id, worker_id=worker_id, progress_json=prog_json
            )
            if not ok:
                return JSONResponse(status_code=400, content={"error": reason})
            return Response(status_code=200)

        err_val = payload.get("error")
        err_str = str(err_val) if err_val else None
        out_json = (
            json.dumps(payload.get("output"), ensure_ascii=False)
            if "output" in payload and err_str is None
            else None
        )
        is_stream_bool = str(isStream or "false").lower() == "true"

        code, job_row = serverless.db.complete_job_attempt(
            attempt_id=attempt_id,
            worker_id=worker_id,
            output_json=out_json,
            error=err_str,
            is_stream=is_stream_bool,
            result_ttl_seconds=res_ttl,
        )
        if should_stop_pod and code in ("ok", "already_terminal"):
            serverless.schedule_worker_recycle(worker_id, "Worker requested refresh (stopPod)")

        if job_row is not None:
            serverless.notify_job_done(job_row["id"])

        if code == "attempt_not_found":
            return JSONResponse(status_code=403, content={"error": "Attempt not owned by worker"})
        if code in ("already_terminal", "stale_attempt"):
            return Response(status_code=400, content="request is already completed")
        return Response(status_code=200)

    @app.post("/worker/v2/{endpoint_id}/job-stream/{worker_id}/{attempt_id}")
    async def job_stream(
        request: Request,
        endpoint_id: str,
        worker_id: str,
        attempt_id: str,
    ) -> Response:
        wrow, err = await _auth(request, endpoint_id, worker_id)
        if err is not None:
            return err
        assert wrow is not None

        raw, exceeded = await _read_bounded_body(request, max_payload_bytes)
        if exceeded or raw is None:
            return JSONResponse(status_code=413, content={"error": "Stream chunk too large"})
        try:
            payload = json.loads(raw.decode("utf-8"))
            chunk_val = payload.get("output") if isinstance(payload, dict) else payload
            chunk_json = json.dumps(chunk_val, ensure_ascii=False)
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Malformed JSON stream chunk"})

        ok, reason = serverless.db.append_stream_chunk(
            attempt_id=attempt_id,
            worker_id=worker_id,
            payload_json=chunk_json,
            max_stream_bytes=max_payload_bytes,
        )
        if not ok:
            status = 403 if reason == "attempt_not_found" else 400
            return JSONResponse(status_code=status, content={"error": reason})
        return Response(status_code=200)

    @app.get("/worker/v2/{endpoint_id}/ping/{worker_id}")
    async def ping(
        request: Request,
        endpoint_id: str,
        worker_id: str,
        job_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        check: str | None = Query(default=None),
        reason: str | None = Query(default=None),
    ) -> Response:
        wrow, err = await _auth(request, endpoint_id, worker_id)
        if err is not None:
            return err
        assert wrow is not None

        serverless.record_worker_heartbeat(
            endpoint_id=endpoint_id,
            worker_id=worker_id,
            job_ids_csv=job_id,
            unhealthy_status=status,
            unhealthy_check=check,
            unhealthy_reason=reason,
        )
        return Response(status_code=200)

    return app


class WorkerCallbackServer:
    """Secondary uvicorn server bound strictly to the Docker bridge gateway IP (no signal hijacking)."""

    def __init__(
        self,
        *,
        serverless: ServerlessManager,
        host: str,
        port: int,
        max_payload_bytes: int,
        enforce_peer_ip: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self._app = create_worker_callback_app(
            serverless,
            max_payload_bytes=max_payload_bytes,
            enforce_peer_ip=enforce_peer_ip,
        )
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
            sock.listen(128)
            self.port = int(sock.getsockname()[1])
        except OSError as exc:
            sock.close()
            raise RigpodError(
                f"Cannot bind worker callback server on {self.host}:{self.port}: {exc}. "
                f"Configure a free `serverless_callback_port` in ~/.config/rigpod/config.toml.",
                status_code=503,
                code="callback_port_unavailable",
            ) from exc

        self._sock = sock
        uv_cfg = uvicorn.Config(
            self._app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(uv_cfg)
        # CRITICAL: Do not hijack SIGINT/SIGTERM from the primary Unix-socket uvicorn server!
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]))

        # Wait briefly for uvicorn startup
        for _ in range(50):
            if server.started:
                return
            if self._task.done():
                exc = self._task.exception()
                raise RigpodError(f"Worker callback server exited during startup: {exc}")
            await asyncio.sleep(0.05)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except (TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._server = None
