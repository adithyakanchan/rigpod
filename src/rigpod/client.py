"""Unix-socket HTTP client used by rigpod MCP and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from rigpod.errors import RigpodError, ServiceUnavailableError


class RigpodClient:
    """Thin client talking to the local rigpod service over its Unix domain socket."""

    def __init__(self, socket_path: Path, timeout: float = 60.0) -> None:
        self.socket_path = socket_path
        self.timeout = timeout

    def _make_async_client(self) -> httpx.AsyncClient:
        transport = httpx.AsyncHTTPTransport(uds=str(self.socket_path))
        return httpx.AsyncClient(
            transport=transport,
            base_url="http://rigpod.local",
            timeout=self.timeout,
        )

    def _make_sync_client(self) -> httpx.Client:
        transport = httpx.HTTPTransport(uds=str(self.socket_path))
        return httpx.Client(
            transport=transport,
            base_url="http://rigpod.local",
            timeout=self.timeout,
        )

    @staticmethod
    def _handle_response(resp: httpx.Response) -> Any:
        if resp.status_code < 400:
            return resp.json()
        try:
            body = resp.json()
        except Exception:
            raise RigpodError(
                f"Service error ({resp.status_code}): {resp.text}",
                status_code=resp.status_code,
            )
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            raise RigpodError(
                err.get("message") or str(body),
                status_code=resp.status_code,
                code=err.get("code") or "api_error",
                details=err.get("details") or {},
            )
        if resp.status_code == 422:
            # A service older than this client includes the rejected values in `detail`.
            raise RigpodError("Invalid input", status_code=422, code="validation_error")
        detail = body.get("detail") if isinstance(body, dict) else body
        raise RigpodError(str(detail), status_code=resp.status_code, code="api_error")

    async def request_async(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        if not self.socket_path.exists():
            raise ServiceUnavailableError(
                f"rigpod service is not running (socket not found at {self.socket_path}). "
                f"Start it with `rigpod serve` or `systemctl --user start rigpod`."
            )
        try:
            async with self._make_async_client() as client:
                resp = await client.request(
                    method, path, json=json_body, params=params
                )
                return self._handle_response(resp)
        except httpx.ConnectError as exc:
            raise ServiceUnavailableError(
                f"Cannot connect to rigpod service at {self.socket_path}: {exc}. "
                f"Start it with `rigpod serve` or `systemctl --user start rigpod`."
            ) from exc

    def request_sync(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        if not self.socket_path.exists():
            raise ServiceUnavailableError(
                f"rigpod service is not running (socket not found at {self.socket_path}). "
                f"Start it with `rigpod serve` or `systemctl --user start rigpod`."
            )
        try:
            with self._make_sync_client() as client:
                resp = client.request(method, path, json=json_body, params=params)
                return self._handle_response(resp)
        except httpx.ConnectError as exc:
            raise ServiceUnavailableError(
                f"Cannot connect to rigpod service at {self.socket_path}: {exc}. "
                f"Start it with `rigpod serve` or `systemctl --user start rigpod`."
            ) from exc
