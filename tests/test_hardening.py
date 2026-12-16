"""Regression tests for the security review before the first public release."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import sqlite3
import stat
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from docker.errors import ImageNotFound
from mcp.server.mcpserver.exceptions import ToolError

from rigpod import cli
from rigpod.api import bind_private_unix_socket, create_app
from rigpod.client import RigpodClient
from rigpod.config import DEFAULT_HELPER_IMAGE, RigpodConfig
from rigpod.db import StateDB
from rigpod.errors import ConflictError, RigpodError, ValidationError
from rigpod.mcp_server import build_mcp_server
from rigpod.models import (
    CreateEndpointRequest,
    CreatePodRequest,
    CreateSecretRequest,
    CreateTemplateRequest,
    PodStatus,
    RunJobRequest,
    StartPodRequest,
    StopPodRequest,
    UpdateEndpointRequest,
    UpdatePodRequest,
    WorkerMode,
)
from rigpod.runtime.base import ContainerSpec, WorkerContainerSpec
from rigpod.runtime.docker_rt import DockerRuntime
from rigpod.service import RigpodService
from rigpod.worker_callback import create_worker_callback_app
from tests.fake_runtime import FakeContainer, FakeGpuProvider, FakeRuntime

IMAGE = "ubuntu:22.04"
OTHER_IMAGE = "nvidia/cuda:12.4.1-base-ubuntu22.04"
SENTINEL = "dummy-credential-5f1c"


async def _eventually(check, what: str, timeout: float = 5.0) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if result := await check():
            return result
        await asyncio.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {what}")


async def _running_pod(service: RigpodService, **fields: Any):
    req = {"name": "p", "image": IMAGE, "gpuCount": 0, "keepAlive": True, **fields}
    pod = await service.create_pod(CreatePodRequest(**req))

    async def check():
        cur = await service.get_pod(pod.podId)
        return cur if cur.status == PodStatus.RUNNING else None

    return await _eventually(check, "pod to run")


async def _endpoint_with_worker(service: RigpodService, **fields: Any):
    req = {"name": "ep", "image": IMAGE, "workerMode": WorkerMode.SDK, "gpuCount": 1, **fields}
    ep = await service.serverless.create_endpoint(CreateEndpointRequest(**req))
    await service.serverless.run_job(ep.endpointId, RunJobRequest(input={"x": 1}))

    async def check():
        rows = service.db.list_workers(ep.endpointId, live_only=True)
        return rows[0] if rows and rows[0]["container_ip"] else None

    return ep, await _eventually(check, "worker to start")


def _worker_container(worker_id: str, instance_id: str | None) -> FakeContainer:
    spec = WorkerContainerSpec(
        worker_id=worker_id,
        endpoint_id="ep-x",
        container_name=f"rigpod-{worker_id}",
        image=IMAGE,
        gpu_uuids=[],
        use_cdi=False,
        network_name="rigpod-serverless",
        shm_size_mb=64,
        memory_limit_mb=None,
        cpu_count=None,
        pids_limit=100,
        log_max_size="10m",
        log_max_file="1",
        instance_id=instance_id,
    )
    return FakeContainer(spec=spec, container_id=f"cid-{worker_id}")


def _in_process_client(service: RigpodService) -> RigpodClient:
    app = create_app(service)

    class Client(RigpodClient):
        async def request_async(self, method, path, *, json_body=None, params=None):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                resp = await http.request(method, path, json=json_body, params=params)
                return self._handle_response(resp)

    return Client(service.config.socket_path)


# ------------------------------------------------------------------
# 1. Containers of other rigpod instances
# ------------------------------------------------------------------


async def test_startup_only_removes_workers_of_this_instance(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    for wid, owner in (("own", tmp_config.instance_id), ("foreign", "other"), ("unknown", None)):
        fake_runtime.containers[f"cid-{wid}"] = _worker_container(wid, owner)

    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    try:
        assert set(fake_runtime.containers) == {"cid-foreign", "cid-unknown"}
    finally:
        await svc.stop()
        db.close()


async def test_copied_data_directory_cannot_remove_original_workers(
    tmp_config: RigpodConfig,
    tmp_path: Path,
    fake_runtime: FakeRuntime,
    fake_gpu: FakeGpuProvider,
):
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    ep, worker = await _endpoint_with_worker(svc)
    await svc.stop()
    db.close()

    copy_cfg = replace(tmp_config, data_root=tmp_path / "copy")
    shutil.copytree(tmp_config.data_root, copy_cfg.data_root)
    db = StateDB(copy_cfg.db_path)
    svc = RigpodService(copy_cfg, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    try:
        await svc.serverless.autoscale_once()  # the periodic retry must not remove it either
        cid = worker["container_id"]
        assert fake_runtime.containers[cid].running
        # The GPU really is in use, so it stays reserved until that container is gone.
        assert (await svc.get_capacity()).freeGpuCount == 0
        fake_runtime.containers.pop(cid)
        svc.db.purge_endpoint_queue(ep.endpointId)
        await svc.serverless.autoscale_once()
        assert (await svc.get_capacity()).freeGpuCount == 1
    finally:
        await svc.stop()
        db.close()


async def test_pod_operations_refuse_a_foreign_container(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod = await _running_pod(service)
    container = fake_runtime.containers[pod.containerId]
    assert isinstance(container.spec, ContainerSpec)
    container.spec = replace(container.spec, instance_id="other")

    for operation in (
        service.stop_pod(pod.podId, StopPodRequest()),
        service.delete_pod(pod.podId),
        service.update_pod(pod.podId, UpdatePodRequest(env={"A": "1"}, recreate=True)),
    ):
        with pytest.raises(ConflictError, match="another rigpod instance"):
            await operation
    assert container.running
    assert Path(pod.workspacePath).is_dir()

    # Containers from before instance labels still work: the pod label and saved ID match.
    container.spec = replace(container.spec, instance_id=None)
    assert (await service.stop_pod(pod.podId, StopPodRequest())).status == PodStatus.EXITED


# ------------------------------------------------------------------
# 2. Secret inheritance
# ------------------------------------------------------------------


async def test_pod_secrets_are_inherited_only_when_unambiguous(
    service: RigpodService, fake_runtime: FakeRuntime
):
    for name in ("TMPL_SECRET", "OTHER_SECRET"):
        await service.create_secret(CreateSecretRequest(name=name, value=SENTINEL))
    await service.create_template(
        CreateTemplateRequest(name="t", image=IMAGE, gpuCount=0, secretNames=["TMPL_SECRET"])
    )

    async def secrets_of(name: str, **fields: Any) -> list[str]:
        pod = await _running_pod(service, name=name, templateId="t", **fields)
        env = fake_runtime.created_specs[-1].env
        assert {k for k, v in env.items() if v == SENTINEL} == set(pod.secretNames)
        return pod.secretNames

    assert await secrets_of("inherits", image=None) == ["TMPL_SECRET"]
    assert await secrets_of("same-image") == ["TMPL_SECRET"]
    assert await secrets_of("none", secretNames=[]) == []
    assert await secrets_of("replaces", secretNames=["OTHER_SECRET"]) == ["OTHER_SECRET"]

    with pytest.raises(ConflictError) as exc:
        await service.create_pod(
            CreatePodRequest(name="x", templateId="t", image=OTHER_IMAGE, gpuCount=0)
        )
    assert exc.value.details["inheritedSecretNames"] == ["TMPL_SECRET"]
    assert await secrets_of("new-image-none", image=OTHER_IMAGE, secretNames=[]) == []
    assert await secrets_of("new-image", image=OTHER_IMAGE, secretNames=["TMPL_SECRET"]) == [
        "TMPL_SECRET"
    ]


async def test_pod_image_update_requires_secret_confirmation(
    service: RigpodService, fake_runtime: FakeRuntime
):
    await service.create_secret(CreateSecretRequest(name="TOKEN", value=SENTINEL))
    pod = await _running_pod(service, secretNames=["TOKEN"])

    with pytest.raises(ConflictError, match="secretNames"):
        await service.update_pod(pod.podId, UpdatePodRequest(image=OTHER_IMAGE, recreate=True))
    assert fake_runtime.containers[pod.containerId].running  # refused before touching anything

    updated = await service.update_pod(
        pod.podId, UpdatePodRequest(image=OTHER_IMAGE, secretNames=[], recreate=True)
    )
    assert updated.secretNames == []
    assert SENTINEL not in fake_runtime.created_specs[-1].env.values()


async def test_endpoint_secrets_follow_the_same_rules(service: RigpodService):
    manager = service.serverless
    await service.create_secret(CreateSecretRequest(name="TOKEN", value=SENTINEL))
    await service.create_template(
        CreateTemplateRequest(name="t", image=IMAGE, gpuCount=0, secretNames=["TOKEN"])
    )

    async def create(name: str, **fields: Any):
        return await manager.create_endpoint(
            CreateEndpointRequest(name=name, templateId="t", **fields)
        )

    assert (await create("a")).secretNames == ["TOKEN"]
    assert (await create("b", secretNames=[])).secretNames == []
    with pytest.raises(ConflictError, match="secretNames"):
        await create("c", image=OTHER_IMAGE)
    with pytest.raises(ConflictError, match="secretNames"):
        await manager.update_endpoint("a", UpdateEndpointRequest(image=OTHER_IMAGE))
    updated = await manager.update_endpoint(
        "a", UpdateEndpointRequest(image=OTHER_IMAGE, secretNames=[])
    )
    assert updated.secretNames == []


async def test_reserved_worker_env_in_template_is_a_clear_error(service: RigpodService):
    await service.create_template(
        CreateTemplateRequest(
            name="t", image=IMAGE, gpuCount=0, env={"RUNPOD_AI_API_KEY": SENTINEL}
        )
    )
    with pytest.raises(ValidationError, match="RUNPOD_AI_API_KEY") as exc:
        await service.serverless.create_endpoint(CreateEndpointRequest(name="e", templateId="t"))
    assert SENTINEL not in exc.value.message


# ------------------------------------------------------------------
# 3. Credentials in responses, errors, and storage
# ------------------------------------------------------------------


async def test_jupyter_token_is_only_returned_on_request_and_rotates(
    service: RigpodService, fake_runtime: FakeRuntime
):
    pod = await _running_pod(service, enableJupyter=True)
    token = fake_runtime.jupyter_calls[-1][1]

    api = _in_process_client(service)
    for path in ("/v1/pods", f"/v1/pods/{pod.podId}"):
        assert token not in json.dumps(await api.request_async("GET", path))
    assert token not in json.dumps(service.db.get_pod(pod.podId))

    link = await api.request_async("GET", f"/v1/pods/{pod.podId}/jupyter-url")
    assert link["jupyterUrl"].endswith(f"/?token={token}")

    await service.stop_pod(pod.podId, StopPodRequest())
    with pytest.raises(ConflictError):
        await service.get_jupyter_url(pod.podId)
    await service.start_pod(pod.podId, StartPodRequest())
    new_token = fake_runtime.jupyter_calls[-1][1]
    assert new_token != token
    assert (await service.get_jupyter_url(pod.podId)).jupyterUrl.endswith(new_token)


def test_jupyter_token_is_not_a_process_argument(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def raw_exec(_cid: str, cmd: list[str], **kwargs: Any) -> tuple[int, bytes]:
        calls.append((cmd, kwargs))
        return 0, b"LAB\n"

    runtime = DockerRuntime()
    monkeypatch.setattr(runtime, "_raw_exec", raw_exec)
    assert runtime.start_jupyter_server("cid", token=SENTINEL)[0] is True
    assert all(SENTINEL not in " ".join(cmd) for cmd, _ in calls)
    assert calls[-1][1]["env"] == {"JUPYTER_TOKEN": SENTINEL}


INVALID_REQUESTS: list[tuple[str, str, dict[str, Any]]] = [
    ("POST", "/v1/secrets", {"name": "A", "value": SENTINEL * 5000}),
    ("POST", "/v1/secrets", {"name": f"bad {SENTINEL}", "value": "v"}),
    ("POST", "/v1/secrets", {"name": "A", "value": [SENTINEL]}),
    ("POST", "/v1/secrets", {"name": "A", "value": "v", SENTINEL: 1}),
    (
        "POST",
        "/v1/registries",
        {"name": "r", "server": "ghcr.io", "username": "u", "password": SENTINEL * 2000},
    ),
    ("POST", "/v1/registries", {"name": "r", "server": f"u:{SENTINEL} @x", "username": "u", "password": "p"}),
    ("POST", "/v1/pods", {"name": "p", "image": "i", "env": {"K": {"nested": SENTINEL}}}),
    ("POST", "/v1/pods", {"name": "p", "image": "i", "env": {f"K={SENTINEL}": "v"}}),
    ("POST", "/v1/pods", {"name": "p", "image": "i", "env": {SENTINEL: 5}}),
    ("POST", "/v1/pods", {"name": "p", "image": "i", "ports": [SENTINEL]}),
    ("POST", "/v1/pods", {"name": "p", "image": "i", "sshPublicKey": SENTINEL}),
    ("POST", "/v1/endpoints", {"name": "e", "image": "i", "httpHealthPath": SENTINEL}),
    ("POST", "/v1/endpoints", {"name": "e", "image": "i", "workerMode": SENTINEL}),
]


@pytest.mark.parametrize(("method", "path", "body"), INVALID_REQUESTS)
async def test_rejected_values_are_not_echoed(
    service: RigpodService, monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: dict
):
    with pytest.raises(RigpodError) as exc:
        await _in_process_client(service).request_async(method, path, json_body=body)
    assert exc.value.status_code == 422
    assert exc.value.code == "validation_error"
    assert len(exc.value.message) > len("Invalid input. ")
    assert SENTINEL not in exc.value.message + json.dumps(exc.value.details)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise exc.value

    monkeypatch.setattr(RigpodClient, "request_sync", fail)
    result = CliRunner().invoke(cli.main, ["secrets", "set", "A", "--value-stdin"], input="v")
    assert result.exit_code == 1
    assert exc.value.message in result.output


async def test_invalid_json_body_is_not_echoed(service: RigpodService):
    transport = httpx.ASGITransport(app=create_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        resp = await http.post(
            "/v1/secrets",
            content=f'{{"value": "{SENTINEL}" oops',
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 422
    assert SENTINEL not in resp.text


def test_client_hides_validation_details_from_an_older_service(tmp_path: Path):
    resp = httpx.Response(422, json={"detail": [{"loc": ["body"], "input": SENTINEL}]})
    with pytest.raises(RigpodError) as exc:
        RigpodClient(tmp_path / "s")._handle_response(resp)
    assert SENTINEL not in str(exc.value)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("create-secret", {"name": "A", "value": [SENTINEL]}),  # rejected by the MCP SDK
        ("create-secret", {"name": "A", "value": SENTINEL * 5000}),  # rejected by the API
        ("create-registry", {"name": "r", "server": "s", "password": SENTINEL}),
        ("create-pod", {"name": "p", "env": {SENTINEL: {"x": SENTINEL}}}),
    ],
)
async def test_mcp_errors_do_not_echo_arguments(
    service: RigpodService, tool: str, arguments: dict[str, Any]
):
    mcp = build_mcp_server(client=_in_process_client(service))
    with pytest.raises(ToolError) as exc:
        await mcp.call_tool(tool, arguments)
    assert "validation_error" in str(exc.value)
    error: BaseException | None = exc.value
    while error is not None:  # a logged traceback includes every chained error
        assert SENTINEL not in str(error)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)


async def test_credentials_are_encrypted_in_the_database(
    service: RigpodService, fake_runtime: FakeRuntime
):
    req = CreatePodRequest(
        name="p", image=IMAGE, gpuCount=0, keepAlive=True, env={"K": SENTINEL}, requestKey="rk"
    )
    pod = await service.create_pod(req)
    assert (await service.create_pod(req)).podId == pod.podId  # still idempotent
    with pytest.raises(ConflictError):
        await service.create_pod(req.model_copy(update={"env": {"K": "different"}}))

    await service.create_template(CreateTemplateRequest(name="t", image=IMAGE, env={"K": SENTINEL}))
    await service.serverless.create_endpoint(
        CreateEndpointRequest(name="e", image=IMAGE, gpuCount=0, env={"K": SENTINEL})
    )

    async def started():
        return fake_runtime.created_specs

    assert (await _eventually(started, "container"))[-1].env["K"] == SENTINEL
    for path in service.config.data_root.glob("rigpod.db*"):
        assert SENTINEL.encode() not in path.read_bytes(), path.name
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


async def test_plaintext_from_older_versions_is_encrypted_on_start(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    req = CreatePodRequest(
        name="p",
        image=IMAGE,
        gpuCount=0,
        keepAlive=True,
        enableJupyter=True,
        env={"K": SENTINEL},
        requestKey="rk",
    )
    pod = await svc.create_pod(req)

    async def ready():
        return (await svc.get_pod(pod.podId)).accessInfo

    info = await _eventually(ready, "access info")
    await svc.stop()

    # Put back what v0.3.0 stored.
    from rigpod.models import canonical_request_fingerprint

    info.jupyterUrl = f"{info.jupyterUrl}?token={SENTINEL}-jupyter"
    db.update_pod(
        pod.podId,
        env_json=json.dumps({"K": SENTINEL}),
        jupyter_token=f"{SENTINEL}-jupyter",
        access_info_json=info.model_dump_json(),
        request_fingerprint=json.dumps(canonical_request_fingerprint(req), sort_keys=True),
    )

    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    try:
        assert SENTINEL not in (await svc.get_pod(pod.podId)).model_dump_json()
        assert (await svc.get_jupyter_url(pod.podId)).jupyterUrl.endswith(f"{SENTINEL}-jupyter")
        assert (await svc.create_pod(req)).podId == pod.podId  # old requestKey still matches
        for path in tmp_config.data_root.glob("rigpod.db*"):
            assert SENTINEL.encode() not in path.read_bytes(), path.name
    finally:
        await svc.stop()
        db.close()


async def test_lost_master_key_still_allows_listing_and_stopping(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    pod = await _running_pod(svc, env={"K": SENTINEL})
    await svc.create_template(CreateTemplateRequest(name="t", image=IMAGE, env={"K": SENTINEL}))
    await svc.serverless.create_endpoint(
        CreateEndpointRequest(name="e", image=IMAGE, gpuCount=0, env={"K": SENTINEL})
    )
    await svc.stop()
    tmp_config.master_key_path.unlink()

    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    try:
        assert len(await svc.list_pods()) == 1
        assert len(await svc.list_templates()) == 1
        assert len(await svc.serverless.list_endpoints()) == 1
        await svc.stop_pod(pod.podId, StopPodRequest())
        with pytest.raises(RigpodError, match="Restore the original master key"):
            await svc.create_pod(CreatePodRequest(name="p2", templateId="t", gpuCount=0))
        await svc.delete_pod(pod.podId)
    finally:
        await svc.stop()
        db.close()


async def test_wal_left_by_an_older_version_is_cleared_and_private(
    tmp_config: RigpodConfig, fake_runtime: FakeRuntime, fake_gpu: FakeGpuProvider
):
    StateDB(tmp_config.db_path).close()
    old = sqlite3.connect(tmp_config.db_path, isolation_level=None)
    old.execute("PRAGMA secure_delete = OFF")
    old.execute("CREATE TABLE gone (v TEXT)")
    old.execute("INSERT INTO gone VALUES (?)", (SENTINEL,))
    old.execute("DROP TABLE gone")  # no live row holds the value any more, only the WAL
    wal = tmp_config.db_path.with_name("rigpod.db-wal")
    sidecars = [wal, tmp_config.db_path.with_name("rigpod.db-shm")]
    # Copy the files as a killed service leaves them: closing normally would remove the WAL.
    saved = {path: path.read_bytes() for path in (tmp_config.db_path, *sidecars)}
    old.close()
    for path, content in saved.items():
        path.write_bytes(content)
        path.chmod(0o644)
    assert SENTINEL.encode() in saved[wal]

    db = StateDB(tmp_config.db_path)
    svc = RigpodService(tmp_config, db, fake_runtime, fake_gpu, start_callback_server=False)
    await svc.start()
    try:
        for path in sidecars:
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name
        for path in (tmp_config.db_path, wal):
            assert SENTINEL.encode() not in path.read_bytes(), path.name
    finally:
        await svc.stop()
        db.close()


@pytest.mark.parametrize(
    ("args", "option"),
    [
        (["secrets", "set", "A", "--value", SENTINEL], "--value"),
        (
            ["registries", "add", "--name", "r", "--server", "s", "--username", "u"]
            + ["--password", SENTINEL],
            "--password",
        ),
    ],
)
def test_cli_warns_about_credentials_in_arguments(
    monkeypatch: pytest.MonkeyPatch, args: list[str], option: str
):
    saved = {"name": "A", "registryId": "r", "server": "s"}
    monkeypatch.setattr(RigpodClient, "request_sync", lambda *_a, **_k: saved)
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0
    assert f"Warning: {option}" in result.output
    assert SENTINEL not in result.output


def test_cli_does_not_echo_a_malformed_env_value():
    args = ["pods", "create", "--name", "p", "--image", "i", "--env", SENTINEL]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 2
    assert SENTINEL not in result.output


# ------------------------------------------------------------------
# 4. Network isolation and worker callbacks
# ------------------------------------------------------------------

NETWORK = {
    "network_name": "rigpod-serverless",
    "bridge_name": "rigpod0",
    "subnet": "172.30.240.0/24",
    "gateway": "172.30.240.1",
}


class FakeNetworks:
    def __init__(self, **overrides: Any) -> None:
        self.removed = False
        self.attrs: dict[str, Any] = {
            "Driver": "bridge",
            "Labels": {"rigpod.managed": "true"},
            "IPAM": {"Config": [{"Subnet": NETWORK["subnet"], "Gateway": NETWORK["gateway"]}]},
            "Options": {
                "com.docker.network.bridge.name": "rigpod0",
                "com.docker.network.bridge.enable_icc": "false",
            },
            "Containers": {"c1": {}},
            **overrides,
        }

    def get(self, _name: str) -> FakeNetworks:
        return self

    def reload(self) -> None: ...

    def remove(self) -> None:
        self.removed = True

    def create(self, **_kwargs: Any) -> FakeNetworks:
        return self


def _runtime_with(monkeypatch: pytest.MonkeyPatch, **client: Any) -> DockerRuntime:
    runtime = DockerRuntime()
    monkeypatch.setattr(runtime, "_get_client", lambda: SimpleNamespace(**client))
    return runtime


ICC_ON = {
    "com.docker.network.bridge.name": "rigpod0",
    "com.docker.network.bridge.enable_icc": "true",
}


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"Options": ICC_ON}, "container-to-container"),
        ({"Labels": {}}, "managed by rigpod"),
        ({"Labels": {}, "Containers": {}}, "managed by rigpod"),
        ({"Driver": "macvlan"}, "driver"),
        ({"IPAM": {"Config": [{"Subnet": "10.0.0.0/8", "Gateway": "10.0.0.1"}]}}, "subnet"),
    ],
)
def test_network_without_the_expected_isolation_is_rejected(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], reason: str
):
    networks = FakeNetworks(**overrides)
    with pytest.raises(ConflictError, match=reason):
        _runtime_with(monkeypatch, networks=networks).ensure_serverless_network(**NETWORK)
    assert networks.removed is False


def test_valid_network_is_reused_and_empty_managed_one_recreated(monkeypatch: pytest.MonkeyPatch):
    networks = FakeNetworks()
    runtime = _runtime_with(monkeypatch, networks=networks)
    assert runtime.ensure_serverless_network(**NETWORK) == (NETWORK["gateway"], False)
    assert networks.removed is False

    networks = FakeNetworks(Options=ICC_ON, Containers={})
    runtime = _runtime_with(monkeypatch, networks=networks)
    assert runtime.ensure_serverless_network(**NETWORK) == (NETWORK["gateway"], True)
    assert networks.removed is True


async def test_worker_callbacks_need_a_known_address_and_a_live_worker(
    service: RigpodService, fake_runtime: FakeRuntime
):
    ep, worker = await _endpoint_with_worker(service)
    token = fake_runtime.created_worker_specs[-1].env["RUNPOD_AI_API_KEY"]

    def verify(peer_ip: str | None) -> int:
        return service.serverless.verify_worker_auth(
            endpoint_id=ep.endpointId,
            worker_id=worker["id"],
            auth_header=token,
            peer_ip=peer_ip,
        )[1]

    assert verify(worker["container_ip"]) == 200
    assert verify(None) == 403
    service.db.update_worker(worker["id"], container_ip=None)
    assert verify(worker["container_ip"]) == 429

    # A callback that arrives early waits until the address is recorded.
    app = create_worker_callback_app(service.serverless)
    transport = httpx.ASGITransport(app=app, client=(worker["container_ip"], 1))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        ping = asyncio.create_task(
            http.get(
                f"/worker/v2/{ep.endpointId}/ping/{worker['id']}", headers={"authorization": token}
            )
        )
        await asyncio.sleep(0.2)
        assert not ping.done()
        service.db.update_worker(worker["id"], container_ip=worker["container_ip"])
        assert (await ping).status_code == 200

    await service.serverless._stop_and_remove_worker(worker["id"], reason="test")
    assert verify(worker["container_ip"]) == 401
    assert service.db.get_worker(worker["id"])["token_hash"] == ""


# ------------------------------------------------------------------
# 5. Volumes, helper image, proxies
# ------------------------------------------------------------------


def test_volume_mode_must_be_known(capsys: pytest.CaptureFixture[str]):
    parsed = cli._parse_volume_specs(("v:/a", "v:/b:rw", "v:/c:RO"))
    assert [p["readOnly"] for p in parsed] == [False, False, True]
    for bad in ("readonly", "", "r"):
        with pytest.raises(SystemExit):
            cli._parse_volume_specs((f"v:/a:{bad}",))
        assert "expected ro or rw" in capsys.readouterr().err


def test_helper_is_never_replaced_by_another_local_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    class Images:
        requested: list[str] = []

        def get(self, name: str) -> None:
            self.requested.append(name)
            raise ImageNotFound("missing")

        def pull(self, name: str) -> None:
            self.requested.append(name)
            raise ImageNotFound("offline")

    class Containers:
        def run(self, *_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("must not run a container")

    runtime = _runtime_with(monkeypatch, images=Images(), containers=Containers())
    (tmp_path / "ws").mkdir()
    assert runtime.workspace_size_bytes(str(tmp_path / "ws")) is None
    assert runtime.cleanup_workspace(str(tmp_path / "ws"))[0] is True
    assert set(Images.requested) == {DEFAULT_HELPER_IMAGE}
    assert "@sha256:" in DEFAULT_HELPER_IMAGE


@pytest.mark.parametrize("enabled", [False, True])
def test_docker_proxy_credentials_are_not_injected_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
):
    seen: dict[str, Any] = {}

    class Created(Exception): ...

    def create(**kwargs: Any) -> None:
        seen.update(kwargs)
        raise Created

    runtime = DockerRuntime(**({"inject_docker_proxy": True} if enabled else {}))
    client = SimpleNamespace(containers=SimpleNamespace(create=create))
    monkeypatch.setattr(runtime, "_get_client", lambda: client)
    with pytest.raises(Created):
        runtime.create_and_start_worker_container(_worker_container("w", "i").spec)  # type: ignore[arg-type]
    assert seen["use_config_proxy"] is enabled


# ------------------------------------------------------------------
# 6. Socket path
# ------------------------------------------------------------------


@pytest.fixture
def short_dir():
    # Unix socket paths are limited to about 100 characters, which tmp_path can exceed.
    path = Path(tempfile.mkdtemp(prefix="rp-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_socket_does_not_replace_files_or_links(short_dir: Path):
    target = short_dir / "data.txt"
    target.write_text("keep")
    with pytest.raises(RuntimeError, match="not a socket"):
        bind_private_unix_socket(target)
    link = short_dir / "link.sock"
    link.symlink_to(target)
    with pytest.raises(RuntimeError, match="not a socket"):
        bind_private_unix_socket(link)
    assert target.read_text() == "keep"


def test_socket_does_not_change_a_shared_directory(short_dir: Path):
    short_dir.chmod(0o755)
    (short_dir / "other.txt").touch()
    with pytest.raises(RuntimeError, match="dedicated directory"):
        bind_private_unix_socket(short_dir / "rigpod.sock")
    assert stat.S_IMODE(short_dir.stat().st_mode) == 0o755

    (short_dir / "real").mkdir()
    (short_dir / "alias").symlink_to(short_dir / "real")
    with pytest.raises(RuntimeError, match="real directory"):
        bind_private_unix_socket(short_dir / "alias" / "rigpod.sock")


def test_stale_socket_is_replaced_but_a_live_one_is_not(short_dir: Path):
    short_dir.chmod(0o755)  # otherwise empty, so it is tightened
    path = short_dir / "rigpod.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(path))
    with bind_private_unix_socket(path):
        assert stat.S_IMODE(short_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        with pytest.raises(RuntimeError, match="already listening"):
            bind_private_unix_socket(path)


# ------------------------------------------------------------------
# 7. SSH key selection
# ------------------------------------------------------------------


def test_ssh_key_must_be_chosen_when_several_exist(
    service: RigpodService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    first, second = (f"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI{c * 40}" for c in "ab")

    authorized = ssh_dir / "authorized_keys"
    authorized.write_text(f"# laptop\n{first} me@laptop\n{first} same-key-again\n")
    assert service._resolve_ssh_public_key(None) == f"{first} me@laptop"

    authorized.write_text(f"{first} me@laptop\n{second} someone@else\n")
    with pytest.raises(ValidationError, match="Found 2 SSH keys"):
        service._resolve_ssh_public_key(None)
    assert service._resolve_ssh_public_key(second) == second
    service.config.default_ssh_public_key = first
    assert service._resolve_ssh_public_key(None) == first


def test_default_socket_directory_is_created_private(short_dir: Path):
    path = short_dir / "state" / "rigpod" / "rigpod.sock"
    old_umask = os.umask(0o022)
    try:
        with bind_private_unix_socket(path):
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    finally:
        os.umask(old_umask)
