"""Pydantic v2 models for rigpod API, MCP tools, and internal state."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

POD_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
PORT_SPEC_RE = re.compile(r"^(\d{1,5})(?:/(http|https|tcp|udp))?$")
FORBIDDEN_ENV_KEYS = frozenset({"NVIDIA_VISIBLE_DEVICES"})


class PodStatus(StrEnum):
    PROVISIONING = "PROVISIONING"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    EXITED = "EXITED"
    ERROR = "ERROR"


class ProcessStatus(StrEnum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"
    INTERRUPTED = "INTERRUPTED"


class PullProgress(BaseModel):
    status: str = "pending"
    message: str | None = None
    completedBytes: int = 0
    totalBytes: int = 0
    percent: float | None = None
    layersDone: int = 0
    layersTotal: int = 0


class PortMapping(BaseModel):
    containerPort: int
    protocol: str = "tcp"
    serviceType: str = "tcp"  # "http", "https", "tcp", "udp"
    hostIp: str = "127.0.0.1"
    hostPort: int | None = None
    hostUrl: str | None = None
    sshTunnelCommand: str | None = None


class ExternalGpuProcess(BaseModel):
    pid: int
    usedMemoryMb: int | None = None


class GpuInfo(BaseModel):
    index: int
    uuid: str
    name: str
    memoryTotalMb: int
    memoryUsedMb: int
    memoryFreeMb: int
    utilizationPercent: int | None = None
    temperatureC: int | None = None
    allocatedPodId: str | None = None
    externalProcesses: list[ExternalGpuProcess] = Field(default_factory=list)
    cdiAvailable: bool = False


class DiskCapacity(BaseModel):
    path: str
    totalGb: float
    freeGb: float
    usedGb: float


class CapacityResponse(BaseModel):
    hostname: str
    cpuCount: int
    memoryTotalMb: int
    memoryAvailableMb: int
    gpus: list[GpuInfo]
    freeGpuCount: int
    totalGpuCount: int
    dockerAvailable: bool
    dockerVersion: str | None = None
    cdiAvailable: bool = False
    dataDisk: DiskCapacity
    dockerDisk: DiskCapacity | None = None
    activePodCount: int
    totalPodCount: int


class CreatePodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    image: str = Field(..., min_length=1, max_length=512)
    gpuCount: int = Field(default=1, ge=0, le=64)
    gpuIds: list[str] | None = None
    command: list[str] | None = None
    keepAlive: bool = False
    env: dict[str, str] = Field(default_factory=dict)
    ports: list[str] = Field(default_factory=list)
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    workdir: str = Field(default="/workspace", min_length=1, max_length=512)
    requestKey: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise ValueError(
                "name must start with alphanumeric and contain only [a-zA-Z0-9._-] (max 64 chars)"
            )
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str]) -> dict[str, str]:
        for k in v:
            if not k or "=" in k or "\x00" in k:
                raise ValueError(f"Invalid environment variable key: {k!r}")
            if k.upper() in FORBIDDEN_ENV_KEYS:
                raise ValueError(
                    f"Environment variable {k!r} is managed by rigpod and cannot be set by callers"
                )
        return v

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, v: list[str]) -> list[str]:
        for spec in v:
            m = PORT_SPEC_RE.match(spec.strip())
            if not m:
                raise ValueError(
                    f"Invalid port spec {spec!r}; expected '<port>' or '<port>/<http|https|tcp|udp>'"
                )
            port_num = int(m.group(1))
            if not (1 <= port_num <= 65535):
                raise ValueError(f"Port number out of range: {port_num}")
        return [s.strip() for s in v]

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str) -> str:
        if not v.startswith("/") or "\x00" in v:
            raise ValueError("workdir must be an absolute path inside the container")
        return v

    @field_validator("command")
    @classmethod
    def _validate_command(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and len(v) == 0:
            raise ValueError("command must be null or a non-empty argv array")
        return v


class StartPodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpuIds: list[str] | None = None
    recreateIfMissing: bool = False


class StopPodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeoutSeconds: int = Field(default=10, ge=1, le=120)


class PodResponse(BaseModel):
    podId: str
    name: str
    image: str
    status: PodStatus
    gpuCount: int
    assignedGpuIds: list[str] = Field(default_factory=list)
    gpuHealthy: bool | None = None
    gpuHealthDetail: str | None = None
    containerId: str | None = None
    containerName: str | None = None
    workdir: str = "/workspace"
    workspacePath: str
    workspaceSizeBytes: int | None = None
    shmSizeMb: int
    memoryLimitMb: int | None = None
    cpuCount: float | None = None
    keepAlive: bool = False
    command: list[str] | None = None
    env: dict[str, str] = Field(default_factory=dict)  # Values always redacted
    ports: list[PortMapping] = Field(default_factory=list)
    pullProgress: PullProgress | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    exitCode: int | None = None
    requestKey: str | None = None
    createdAt: str
    updatedAt: str
    startedAt: str | None = None
    stoppedAt: str | None = None


class DeletePodResponse(BaseModel):
    podId: str
    name: str
    deletedContainer: bool
    containerId: str | None = None
    deletedWorkspace: bool
    workspacePath: str
    removedWorkspaceBytes: int | None = None
    releasedGpuIds: list[str] = Field(default_factory=list)
    interruptedProcessIds: list[str] = Field(default_factory=list)


class ExecPodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str] = Field(..., min_length=1)
    timeoutSeconds: int = Field(default=25, ge=1, le=25)
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str]) -> dict[str, str]:
        for k in v:
            if not k or "=" in k or "\x00" in k:
                raise ValueError(f"Invalid environment variable key: {k!r}")
            if k.upper() in FORBIDDEN_ENV_KEYS:
                raise ValueError(
                    f"Environment variable {k!r} is managed by rigpod and cannot be set by callers"
                )
        return v

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise ValueError("workdir must be an absolute path")
        return v


class ExecPodResponse(BaseModel):
    podId: str
    exitCode: int | None
    output: str
    truncated: bool = False
    timedOut: bool = False
    durationMs: int


class PodLogsResponse(BaseModel):
    podId: str
    logs: str
    nextSince: str | None = None
    truncated: bool = False


class StartProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str] = Field(..., min_length=1)
    name: str | None = Field(default=None, max_length=128)
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str]) -> dict[str, str]:
        for k in v:
            if not k or "=" in k or "\x00" in k:
                raise ValueError(f"Invalid environment variable key: {k!r}")
            if k.upper() in FORBIDDEN_ENV_KEYS:
                raise ValueError(
                    f"Environment variable {k!r} is managed by rigpod and cannot be set by callers"
                )
        return v

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise ValueError("workdir must be an absolute path")
        return v


class StopProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graceSeconds: int = Field(default=5, ge=0, le=20)


class ProcessResponse(BaseModel):
    processId: str
    podId: str
    name: str | None = None
    command: list[str]
    workdir: str
    status: ProcessStatus
    pid: int | None = None
    exitCode: int | None = None
    outputTail: str | None = None
    outputTruncated: bool = False
    startedAt: str
    finishedAt: str | None = None
    updatedAt: str
    signalSent: str | None = None


def redact_env(env: dict[str, str] | None) -> dict[str, str]:
    """Return environment dict with all values redacted."""
    if not env:
        return {}
    return {k: "***REDACTED***" for k in env}


def parse_port_spec(spec: str) -> tuple[int, str, str]:
    """Parse '<port>[/<http|https|tcp|udp>]' -> (port, docker_proto, service_type)."""
    m = PORT_SPEC_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Invalid port spec: {spec!r}")
    port = int(m.group(1))
    kind = m.group(2) or "tcp"
    docker_proto = "udp" if kind == "udp" else "tcp"
    return port, docker_proto, kind


def canonical_request_fingerprint(req: CreatePodRequest) -> dict[str, Any]:
    """Deterministic fingerprint for idempotent requestKey matching."""
    data = req.model_dump()
    data.pop("requestKey", None)
    return data
