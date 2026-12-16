"""NVML GPU discovery, CDI detection, and host resource inspection."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rigpod.models import DiskCapacity, ExternalGpuProcess, GpuInfo


@dataclass
class RawGpuInfo:
    index: int
    uuid: str
    name: str
    memory_total_mb: int
    memory_used_mb: int
    memory_free_mb: int
    utilization_percent: int | None = None
    temperature_c: int | None = None
    external_processes: list[ExternalGpuProcess] = field(default_factory=list)
    cdi_available: bool = False


class GpuProvider(Protocol):
    def list_gpus(self) -> list[RawGpuInfo]: ...
    def detect_cdi_uuids(self) -> set[str]: ...
    def host_memory_mb(self) -> tuple[int, int]: ...
    def cpu_count(self) -> int: ...
    def disk_capacity(self, path: Path) -> DiskCapacity: ...
    def hostname(self) -> str: ...


def detect_cdi_gpu_uuids() -> set[str]:
    """Inspect standard CDI spec locations for nvidia.com/gpu=<UUID> devices."""
    uuids: set[str] = set()
    for base in (Path("/var/run/cdi"), Path("/etc/cdi")):
        if not base.is_dir():
            continue
        for spec_file in list(base.glob("*.yaml")) + list(base.glob("*.yml")) + list(base.glob("*.json")):
            try:
                text = spec_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "nvidia.com/gpu" not in text:
                continue
            for line in text.splitlines():
                s = line.strip()
                # Match YAML/JSON device names like `name: GPU-xxxx` or `"name": "GPU-xxxx"`
                if "GPU-" in s:
                    idx = s.find("GPU-")
                    token = s[idx:].split()[0].strip('",\'')
                    if token.startswith("GPU-") and len(token) >= 12:
                        uuids.add(token)
    return uuids


def get_host_memory_mb() -> tuple[int, int]:
    """Return (total_mb, available_mb) using /proc/meminfo on Linux or sysconf fallback."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total_kb = 0
        avail_kb = 0
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            if total_kb > 0:
                return total_kb // 1024, (avail_kb or total_kb) // 1024
        except (OSError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_mb = (pages * page_size) // (1024 * 1024)
        return total_mb, total_mb
    except (AttributeError, ValueError, OSError):
        return 8192, 4096


def get_disk_capacity(path: Path) -> DiskCapacity:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    gb = 1024 ** 3
    return DiskCapacity(
        path=str(path),
        totalGb=round(usage.total / gb, 2),
        freeGb=round(usage.free / gb, 2),
        usedGb=round(usage.used / gb, 2),
    )


class NvmlGpuProvider:
    """Real Linux host GPU & resource provider backed by NVML (nvidia-ml-py)."""

    def __init__(self) -> None:
        self._nvml_checked = False
        self._pynvml = None

    def _get_nvml(self):
        if not self._nvml_checked:
            self._nvml_checked = True
            try:
                import pynvml  # type: ignore

                pynvml.nvmlInit()
                self._pynvml = pynvml
            except Exception:
                self._pynvml = None
        return self._pynvml

    def detect_cdi_uuids(self) -> set[str]:
        return detect_cdi_gpu_uuids()

    def list_gpus(self) -> list[RawGpuInfo]:
        pynvml = self._get_nvml()
        if pynvml is None:
            return []
        cdi_uuids = self.detect_cdi_uuids()
        gpus: list[RawGpuInfo] = []
        try:
            count = pynvml.nvmlDeviceGetCount()
        except Exception:
            return []

        for idx in range(count):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
                raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
                uuid = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
                raw_name = pynvml.nvmlDeviceGetName(handle)
                name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                mem_total_mb = int(mem.total // (1024 * 1024))
                mem_used_mb = int(mem.used // (1024 * 1024))
                mem_free_mb = int(mem.free // (1024 * 1024))

                util_pct: int | None = None
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    util_pct = int(util.gpu)
                except Exception:
                    pass

                temp_c: int | None = None
                try:
                    temp_c = int(
                        pynvml.nvmlDeviceGetTemperature(
                            handle, pynvml.NVML_TEMPERATURE_GPU
                        )
                    )
                except Exception:
                    pass

                ext_procs: list[ExternalGpuProcess] = []
                try:
                    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    for p in procs:
                        used_mb = (
                            int(p.usedGpuMemory // (1024 * 1024))
                            if getattr(p, "usedGpuMemory", None) is not None
                            and p.usedGpuMemory < (1 << 60)
                            else None
                        )
                        ext_procs.append(ExternalGpuProcess(pid=int(p.pid), usedMemoryMb=used_mb))
                except Exception:
                    pass

                gpus.append(
                    RawGpuInfo(
                        index=idx,
                        uuid=uuid,
                        name=name,
                        memory_total_mb=mem_total_mb,
                        memory_used_mb=mem_used_mb,
                        memory_free_mb=mem_free_mb,
                        utilization_percent=util_pct,
                        temperature_c=temp_c,
                        external_processes=ext_procs,
                        cdi_available=(uuid in cdi_uuids),
                    )
                )
            except Exception:
                continue
        return gpus

    def host_memory_mb(self) -> tuple[int, int]:
        return get_host_memory_mb()

    def cpu_count(self) -> int:
        return os.cpu_count() or 1

    def disk_capacity(self, path: Path) -> DiskCapacity:
        return get_disk_capacity(path)

    def hostname(self) -> str:
        return platform.node() or "localhost"


def raw_gpu_to_info(
    raw: RawGpuInfo,
    allocations: list[tuple[str, str, bool]] | None = None,
    *,
    reclaimable: bool = False,
) -> GpuInfo:
    """Convert raw NVML info + [(owner_type, owner_id, is_shared), ...] into GpuInfo."""
    entries = allocations or []
    pod_ids = [oid for otype, oid, _ in entries if otype == "pod"]
    worker_ids = [oid for otype, oid, _ in entries if otype == "worker"]
    if not entries:
        sharing_mode = "free"
    elif any(not sh for _, _, sh in entries):
        sharing_mode = "exclusive"
    else:
        sharing_mode = "shared"
    return GpuInfo(
        index=raw.index,
        uuid=raw.uuid,
        name=raw.name,
        memoryTotalMb=raw.memory_total_mb,
        memoryUsedMb=raw.memory_used_mb,
        memoryFreeMb=raw.memory_free_mb,
        utilizationPercent=raw.utilization_percent,
        temperatureC=raw.temperature_c,
        allocatedPodId=pod_ids[0] if pod_ids else None,
        allocatedPodIds=pod_ids,
        allocatedWorkerIds=worker_ids,
        reclaimable=reclaimable,
        sharingMode=sharing_mode,
        externalProcesses=raw.external_processes,
        cdiAvailable=raw.cdi_available,
    )
