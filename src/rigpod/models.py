"""Pydantic v2 models for rigpod API, MCP tools, and internal state."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rigpod.validation import InputError

POD_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
SECRET_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
PORT_SPEC_RE = re.compile(r"^(\d{1,5})(?:/(http|https|tcp|udp))?$")
FORBIDDEN_ENV_KEYS = frozenset({"NVIDIA_VISIBLE_DEVICES"})
RESERVED_WORKER_ENV_KEYS = frozenset(
    {
        "NVIDIA_VISIBLE_DEVICES",
        "RUNPOD_POD_ID",
        "RUNPOD_ENDPOINT_ID",
        "RUNPOD_AI_API_KEY",
        "RUNPOD_WEBHOOK_GET_JOB",
        "RUNPOD_WEBHOOK_POST_OUTPUT",
        "RUNPOD_WEBHOOK_POST_STREAM",
        "RUNPOD_WEBHOOK_PING",
        "RUNPOD_PING_INTERVAL",
        "RUNPOD_REALTIME_PORT",
    }
)
FORBIDDEN_MOUNT_PATHS = frozenset(
    {"/", "/etc", "/proc", "/sys", "/dev", "/tmp", "/run", "/var", "/var/run", "/root", "/workspace"}
)
SSH_KEY_PREFIXES = (
    "ssh-ed25519 ",
    "ssh-rsa ",
    "ecdsa-sha2-nistp256 ",
    "ecdsa-sha2-nistp384 ",
    "ecdsa-sha2-nistp521 ",
    "sk-ssh-ed25519@openssh.com ",
    "sk-ecdsa-sha2-nistp256@openssh.com ",
)


def _validate_env_dict(v: dict[str, str]) -> dict[str, str]:
    for k in v:
        if not k or "=" in k or "\x00" in k:
            raise InputError("Environment variable names must be non-empty and contain no '='")
        if k.upper() in FORBIDDEN_ENV_KEYS:
            raise InputError(
                f"Environment variable {k.upper()} is managed by rigpod and cannot be set by callers"
            )
    return v


def _validate_worker_env_dict(v: dict[str, str]) -> dict[str, str]:
    _validate_env_dict(v)
    for k in v:
        if k.upper() in RESERVED_WORKER_ENV_KEYS:
            raise InputError(
                f"Environment variable {k.upper()} is reserved for rigpod serverless worker control and cannot be set"
            )
    return v


def _validate_http_path(v: str) -> str:
    cleaned = v.strip()
    if (
        not cleaned.startswith("/")
        or cleaned.startswith("//")
        or "://" in cleaned
        or any(ch.isspace() or ch == "\x00" for ch in cleaned)
    ):
        raise InputError("HTTP path must be a clean relative path starting with '/'")
    return cleaned


def _validate_ports_list(v: list[str]) -> list[str]:
    for spec in v:
        m = PORT_SPEC_RE.match(spec.strip())
        if not m:
            raise InputError(
                "Invalid port spec; expected '<port>' or '<port>/<http|https|tcp|udp>'"
            )
        port_num = int(m.group(1))
        if not (1 <= port_num <= 65535):
            raise InputError("Port numbers must be between 1 and 65535")
    return [s.strip() for s in v]


def _validate_ssh_public_key(v: str | None) -> str | None:
    if v is None:
        return None
    cleaned = v.strip()
    if not cleaned:
        return None
    if "\n" in cleaned or "\r" in cleaned or "\x00" in cleaned:
        raise InputError("sshPublicKey must be a single OpenSSH public key line")
    if not cleaned.startswith(SSH_KEY_PREFIXES):
        raise InputError(
            "sshPublicKey must start with a standard OpenSSH key type (e.g. ssh-ed25519, ssh-rsa, ecdsa-sha2-*)"
        )
    parts = cleaned.split()
    if len(parts) < 2 or len(parts[1]) < 16:
        raise InputError("sshPublicKey is malformed")
    return cleaned


class PodStatus(StrEnum):
    QUEUED = "QUEUED"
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


class PodAccessInfo(BaseModel):
    sshReady: bool | None = None
    sshCommand: str | None = None
    sshJumpCommand: str | None = None
    sshNote: str | None = None
    jupyterReady: bool | None = None
    jupyterUrl: str | None = None
    jupyterTunnelCommand: str | None = None
    jupyterNote: str | None = None


class JupyterUrlResponse(BaseModel):
    """Sign-in link containing the access token. Only returned when explicitly requested."""

    podId: str
    jupyterUrl: str
    jupyterTunnelCommand: str | None = None


class VolumeMountSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    volumeId: str = Field(..., min_length=1, max_length=128)
    mountPath: str = Field(default="/data", min_length=2, max_length=256)
    readOnly: bool = False

    @field_validator("mountPath")
    @classmethod
    def _validate_mount_path(cls, v: str) -> str:
        norm = v.rstrip("/") or "/"
        if not norm.startswith("/") or "\x00" in norm or ".." in norm.split("/"):
            raise InputError("mountPath must be a clean absolute path without '..'")
        if norm in FORBIDDEN_MOUNT_PATHS:
            raise InputError(f"mountPath {norm!r} is reserved and cannot be used for a shared volume")
        return norm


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
    allocatedPodIds: list[str] = Field(default_factory=list)
    allocatedWorkerIds: list[str] = Field(default_factory=list)
    reclaimable: bool = False
    sharingMode: str = "free"  # "free", "exclusive", "shared"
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
    reclaimableGpuCount: int = 0
    totalGpuCount: int
    dockerAvailable: bool
    dockerVersion: str | None = None
    cdiAvailable: bool = False
    dataDisk: DiskCapacity
    dockerDisk: DiskCapacity | None = None
    activePodCount: int
    queuedPodCount: int = 0
    totalPodCount: int
    endpointCount: int = 0
    activeWorkerCount: int = 0


class CreatePodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    image: str | None = Field(default=None, min_length=1, max_length=512)
    templateId: str | None = Field(default=None, min_length=1, max_length=128)
    gpuCount: int | None = Field(default=None, ge=0, le=64)
    gpuIds: list[str] | None = None
    gpuShared: bool | None = None
    queueIfBusy: bool = False
    command: list[str] | None = None
    keepAlive: bool | None = None
    env: dict[str, str] | None = None
    ports: list[str] | None = None
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    workdir: str | None = Field(default=None, min_length=1, max_length=512)
    autoStopAfterMinutes: int | None = Field(default=None, ge=1, le=43200)
    enableSsh: bool | None = None
    sshPublicKey: str | None = None
    enableJupyter: bool | None = None
    volumes: list[VolumeMountSpec] | None = None
    secretNames: list[str] | None = None
    registryId: str | None = Field(default=None, min_length=1, max_length=128)
    requestKey: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _require_image_or_template(self) -> CreatePodRequest:
        if not self.image and not self.templateId:
            raise InputError("Either `image` or `templateId` must be provided")
        return self

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise InputError(
                "name must start with alphanumeric and contain only [a-zA-Z0-9._-] (max 64 chars)"
            )
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        return _validate_env_dict(v) if v is not None else None

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, v: list[str] | None) -> list[str] | None:
        return _validate_ports_list(v) if v is not None else None

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise InputError("workdir must be an absolute path inside the container")
        return v

    @field_validator("command")
    @classmethod
    def _validate_command(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and len(v) == 0:
            raise InputError("command must be null or a non-empty argv array")
        return v

    @field_validator("sshPublicKey")
    @classmethod
    def _validate_ssh_key(cls, v: str | None) -> str | None:
        return _validate_ssh_public_key(v)


class UpdatePodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=64)
    image: str | None = Field(default=None, min_length=1, max_length=512)
    gpuCount: int | None = Field(default=None, ge=0, le=64)
    gpuIds: list[str] | None = None
    gpuShared: bool | None = None
    command: list[str] | None = None
    keepAlive: bool | None = None
    env: dict[str, str] | None = None
    ports: list[str] | None = None
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    workdir: str | None = Field(default=None, min_length=1, max_length=512)
    autoStopAfterMinutes: int | None = Field(default=None, ge=1, le=43200)
    clearAutoStop: bool = False
    enableSsh: bool | None = None
    sshPublicKey: str | None = None
    enableJupyter: bool | None = None
    volumes: list[VolumeMountSpec] | None = None
    secretNames: list[str] | None = None
    registryId: str | None = None
    recreate: bool = False
    startAfterUpdate: bool = True

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str | None) -> str | None:
        if v is not None and not POD_NAME_RE.match(v):
            raise InputError(
                "name must start with alphanumeric and contain only [a-zA-Z0-9._-] (max 64 chars)"
            )
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        return _validate_env_dict(v) if v is not None else None

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, v: list[str] | None) -> list[str] | None:
        return _validate_ports_list(v) if v is not None else None

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise InputError("workdir must be an absolute path inside the container")
        return v

    @field_validator("sshPublicKey")
    @classmethod
    def _validate_ssh_key(cls, v: str | None) -> str | None:
        return _validate_ssh_public_key(v)


class StartPodRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpuIds: list[str] | None = None
    gpuShared: bool | None = None
    queueIfBusy: bool = False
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
    gpuShared: bool = False
    assignedGpuIds: list[str] = Field(default_factory=list)
    gpuHealthy: bool | None = None
    gpuHealthDetail: str | None = None
    queuePosition: int | None = None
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
    secretNames: list[str] = Field(default_factory=list)
    volumes: list[VolumeMountSpec] = Field(default_factory=list)
    registryId: str | None = None
    templateId: str | None = None
    ports: list[PortMapping] = Field(default_factory=list)
    enableSsh: bool = False
    enableJupyter: bool = False
    accessInfo: PodAccessInfo | None = None
    autoStopAfterMinutes: int | None = None
    autoStopAt: str | None = None
    autoStopped: bool = False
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
        return _validate_env_dict(v)

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise InputError("workdir must be an absolute path")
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
        return _validate_env_dict(v)

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise InputError("workdir must be an absolute path")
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


# ------------------------------------------------------------------
# Step 2: Templates, Shared Volumes, Secrets, Private Registries
# ------------------------------------------------------------------


class CreateTemplateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=512)
    image: str = Field(..., min_length=1, max_length=512)
    gpuCount: int = Field(default=1, ge=0, le=64)
    gpuShared: bool = False
    command: list[str] | None = None
    keepAlive: bool = True
    env: dict[str, str] = Field(default_factory=dict)
    ports: list[str] = Field(default_factory=list)
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    workdir: str = Field(default="/workspace", min_length=1, max_length=512)
    autoStopAfterMinutes: int | None = Field(default=None, ge=1, le=43200)
    enableSsh: bool = False
    enableJupyter: bool = False
    secretNames: list[str] = Field(default_factory=list)
    registryId: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise InputError("Template name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str]) -> dict[str, str]:
        return _validate_env_dict(v)

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, v: list[str]) -> list[str]:
        return _validate_ports_list(v)

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str) -> str:
        if not v.startswith("/") or "\x00" in v:
            raise InputError("workdir must be an absolute path")
        return v


class TemplateResponse(BaseModel):
    templateId: str
    name: str
    description: str | None = None
    image: str
    gpuCount: int
    gpuShared: bool = False
    command: list[str] | None = None
    keepAlive: bool = True
    env: dict[str, str] = Field(default_factory=dict)  # Values always redacted
    ports: list[str] = Field(default_factory=list)
    shmSizeMb: int | None = None
    memoryLimitMb: int | None = None
    cpuCount: float | None = None
    workdir: str = "/workspace"
    autoStopAfterMinutes: int | None = None
    enableSsh: bool = False
    enableJupyter: bool = False
    secretNames: list[str] = Field(default_factory=list)
    registryId: str | None = None
    createdAt: str
    updatedAt: str


class CreateVolumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=512)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise InputError("Volume name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
        return v


class VolumeResponse(BaseModel):
    volumeId: str
    name: str
    description: str | None = None
    hostPath: str
    sizeBytes: int | None = None
    attachedPodIds: list[str] = Field(default_factory=list)
    createdAt: str
    updatedAt: str


class DeleteVolumeResponse(BaseModel):
    volumeId: str
    name: str
    deletedDirectory: bool
    hostPath: str
    removedBytes: int | None = None


class CreateSecretRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    value: str = Field(..., min_length=1, max_length=65536)
    description: str | None = Field(default=None, max_length=512)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not SECRET_NAME_RE.match(v):
            raise InputError("Secret name must be a valid env var name: [A-Za-z_][A-Za-z0-9_]*")
        if v.upper() in FORBIDDEN_ENV_KEYS:
            raise InputError(f"Secret name {v.upper()} is reserved by rigpod")
        return v


class SecretMetadataResponse(BaseModel):
    """Secret metadata only — values are NEVER returned."""

    name: str
    description: str | None = None
    createdAt: str
    updatedAt: str


class CreateRegistryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    server: str = Field(..., min_length=1, max_length=256)
    username: str = Field(..., min_length=1, max_length=256)
    password: str = Field(..., min_length=1, max_length=16384)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise InputError("Registry name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
        return v

    @field_validator("server")
    @classmethod
    def _validate_server(cls, v: str) -> str:
        cleaned = v.strip().removeprefix("https://").removeprefix("http://").rstrip("/")
        if not cleaned or " " in cleaned or "\x00" in cleaned:
            raise InputError("server must be a registry hostname such as ghcr.io")
        return cleaned


class RegistryMetadataResponse(BaseModel):
    """Private registry metadata — password/token is NEVER returned."""

    registryId: str
    name: str
    server: str
    username: str
    createdAt: str
    updatedAt: str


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


# ------------------------------------------------------------------
# Step 4: Local Serverless (Endpoints, Workers, Jobs, Attempts, Streams)
# ------------------------------------------------------------------


class WorkerMode(StrEnum):
    HTTP = "http"
    SDK = "sdk"


class EndpointStatus(StrEnum):
    ACTIVE = "ACTIVE"
    UNHEALTHY = "UNHEALTHY"
    DELETING = "DELETING"


class WorkerStatus(StrEnum):
    PROVISIONING = "PROVISIONING"
    INITIALIZING = "INITIALIZING"
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    DRAINING = "DRAINING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"
    UNCERTAIN = "UNCERTAIN"


class JobStatus(StrEnum):
    IN_QUEUE = "IN_QUEUE"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class AttemptStatus(StrEnum):
    LEASED = "LEASED"
    STOPPING = "STOPPING"
    DONE = "DONE"
    ABANDONED = "ABANDONED"


class CreateEndpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=512)
    image: str | None = Field(default=None, min_length=1, max_length=512)
    templateId: str | None = Field(default=None, min_length=1, max_length=128)
    workerMode: WorkerMode = WorkerMode.SDK
    gpuCount: int | None = Field(default=None, ge=0, le=64)
    gpuShared: bool | None = None
    command: list[str] | None = None
    workdir: str | None = Field(default=None, min_length=1, max_length=512)
    env: dict[str, str] | None = None
    secretNames: list[str] | None = None
    volumes: list[VolumeMountSpec] | None = None
    registryId: str | None = Field(default=None, min_length=1, max_length=128)
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    noNewPrivileges: bool = True
    # HTTP mode settings
    httpPort: int = Field(default=8000, ge=1, le=65535)
    httpHealthPath: str = Field(default="/health", min_length=1, max_length=256)
    httpInvokePath: str = Field(default="/invoke", min_length=1, max_length=256)
    httpEnvelope: str = Field(default="raw", pattern="^(raw|job)$")
    # Scaling & timeouts
    minWorkers: int = Field(default=0, ge=0, le=16)
    maxWorkers: int = Field(default=1, ge=1, le=16)
    idleTimeoutSeconds: int = Field(default=120, ge=1, le=86400)
    startupTimeoutSeconds: int = Field(default=600, ge=10, le=3600)
    executionTimeoutSeconds: int = Field(default=600, ge=5, le=86400)
    queueTtlSeconds: int = Field(default=3600, ge=10, le=86400 * 7)
    resultTtlSeconds: int = Field(default=3600, ge=10, le=86400 * 7)
    maxRetries: int = Field(default=0, ge=0, le=5)
    pingIntervalMs: int = Field(default=10000, ge=1000, le=60000)

    @model_validator(mode="after")
    def _validate_endpoint(self) -> CreateEndpointRequest:
        if not self.image and not self.templateId:
            raise InputError("Either `image` or `templateId` must be provided")
        if self.minWorkers > self.maxWorkers:
            raise InputError("minWorkers cannot exceed maxWorkers")
        return self

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not POD_NAME_RE.match(v):
            raise InputError("Endpoint name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        return _validate_worker_env_dict(v) if v is not None else None

    @field_validator("secretNames")
    @classmethod
    def _validate_secret_names(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        for s in v:
            if s.upper() in RESERVED_WORKER_ENV_KEYS:
                raise InputError(
                    f"Secret name {s.upper()} conflicts with a reserved worker env variable"
                )
        return v

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, v: str | None) -> str | None:
        if v is not None and (not v.startswith("/") or "\x00" in v):
            raise InputError("workdir must be an absolute path")
        return v

    @field_validator("httpHealthPath", "httpInvokePath")
    @classmethod
    def _validate_paths(cls, v: str) -> str:
        return _validate_http_path(v)


class UpdateEndpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=512)
    image: str | None = Field(default=None, min_length=1, max_length=512)
    workerMode: WorkerMode | None = None
    gpuCount: int | None = Field(default=None, ge=0, le=64)
    gpuShared: bool | None = None
    command: list[str] | None = None
    workdir: str | None = None
    env: dict[str, str] | None = None
    secretNames: list[str] | None = None
    volumes: list[VolumeMountSpec] | None = None
    registryId: str | None = None
    shmSizeMb: int | None = Field(default=None, ge=64)
    memoryLimitMb: int | None = Field(default=None, ge=128)
    cpuCount: float | None = Field(default=None, gt=0)
    noNewPrivileges: bool | None = None
    httpPort: int | None = Field(default=None, ge=1, le=65535)
    httpHealthPath: str | None = None
    httpInvokePath: str | None = None
    httpEnvelope: str | None = Field(default=None, pattern="^(raw|job)$")
    minWorkers: int | None = Field(default=None, ge=0, le=16)
    maxWorkers: int | None = Field(default=None, ge=1, le=16)
    idleTimeoutSeconds: int | None = Field(default=None, ge=1, le=86400)
    startupTimeoutSeconds: int | None = Field(default=None, ge=10, le=3600)
    executionTimeoutSeconds: int | None = Field(default=None, ge=5, le=86400)
    queueTtlSeconds: int | None = Field(default=None, ge=10, le=86400 * 7)
    resultTtlSeconds: int | None = Field(default=None, ge=10, le=86400 * 7)
    maxRetries: int | None = Field(default=None, ge=0, le=5)
    pingIntervalMs: int | None = Field(default=None, ge=1000, le=60000)
    resetHealth: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str | None) -> str | None:
        if v is not None and not POD_NAME_RE.match(v):
            raise InputError("Endpoint name must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")
        return v

    @field_validator("env")
    @classmethod
    def _validate_env(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        return _validate_worker_env_dict(v) if v is not None else None

    @field_validator("secretNames")
    @classmethod
    def _validate_secret_names(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        for s in v:
            if s.upper() in RESERVED_WORKER_ENV_KEYS:
                raise InputError(
                    f"Secret name {s.upper()} conflicts with a reserved worker env variable"
                )
        return v

    @field_validator("httpHealthPath", "httpInvokePath")
    @classmethod
    def _validate_paths(cls, v: str | None) -> str | None:
        return _validate_http_path(v) if v is not None else None


class EndpointWorkerSummary(BaseModel):
    workerId: str
    status: WorkerStatus
    configVersion: int
    containerId: str | None = None
    assignedGpuIds: list[str] = Field(default_factory=list)
    activeLeases: int = 0
    jobsCompleted: int = 0
    jobsFailed: int = 0
    idleSince: str | None = None
    lastHeartbeatAt: str | None = None
    error: str | None = None
    createdAt: str


class EndpointHealthSummary(BaseModel):
    workersInitializing: int = 0
    workersIdle: int = 0
    workersRunning: int = 0
    workersDraining: int = 0
    jobsInQueue: int = 0
    jobsInProgress: int = 0
    jobsCompleted: int = 0
    jobsFailed: int = 0


class EndpointResponse(BaseModel):
    endpointId: str
    name: str
    description: str | None = None
    status: EndpointStatus
    configVersion: int
    image: str
    workerMode: WorkerMode
    gpuCount: int
    gpuShared: bool = False
    command: list[str] | None = None
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)  # Redacted
    secretNames: list[str] = Field(default_factory=list)
    volumes: list[VolumeMountSpec] = Field(default_factory=list)
    registryId: str | None = None
    shmSizeMb: int
    memoryLimitMb: int | None = None
    cpuCount: float | None = None
    noNewPrivileges: bool = True
    httpPort: int = 8000
    httpHealthPath: str = "/health"
    httpInvokePath: str = "/invoke"
    httpEnvelope: str = "raw"
    minWorkers: int = 0
    maxWorkers: int = 1
    idleTimeoutSeconds: int = 120
    startupTimeoutSeconds: int = 600
    executionTimeoutSeconds: int = 600
    queueTtlSeconds: int = 3600
    resultTtlSeconds: int = 3600
    maxRetries: int = 0
    pingIntervalMs: int = 10000
    consecutiveFailures: int = 0
    lastError: str | None = None
    warnings: list[str] = Field(default_factory=list)
    health: EndpointHealthSummary = Field(default_factory=EndpointHealthSummary)
    workers: list[EndpointWorkerSummary] = Field(default_factory=list)
    createdAt: str
    updatedAt: str


class RunJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: Any = Field(default_factory=dict)
    waitSeconds: int | None = Field(default=None, ge=0, le=45)
    executionTimeoutSeconds: int | None = Field(default=None, ge=5, le=86400)
    requestKey: str | None = Field(default=None, min_length=1, max_length=128)


class JobStreamChunk(BaseModel):
    seq: int
    output: Any
    createdAt: str


class JobResponse(BaseModel):
    jobId: str
    endpointId: str
    status: JobStatus
    workerId: str | None = None
    input: Any = None
    output: Any = None
    outputTruncated: bool = False
    progress: Any = None
    error: str | None = None
    attempts: int = 0
    maxRetries: int = 0
    streamChunks: list[JobStreamChunk] | None = None
    nextSinceSeq: int | None = None
    streamTruncated: bool = False
    requestKey: str | None = None
    createdAt: str
    startedAt: str | None = None
    finishedAt: str | None = None
    updatedAt: str


class CancelJobResponse(BaseModel):
    jobId: str
    endpointId: str
    status: JobStatus
    cancelled: bool
    note: str | None = None


class PurgeQueueResponse(BaseModel):
    endpointId: str
    purgedJobCount: int
    purgedJobIds: list[str] = Field(default_factory=list)

