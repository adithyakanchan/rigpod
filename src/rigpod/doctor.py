"""Host prerequisite diagnostics for `rigpod doctor` (never runs sudo)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rigpod.config import RigpodConfig
from rigpod.gpu import detect_cdi_gpu_uuids, get_disk_capacity
from rigpod.runtime.docker_rt import is_selinux_enforcing


@dataclass
class CheckResult:
    name: str
    status: str  # "ok", "warn", "fail"
    detail: str
    fix: str | None = None


def detect_distro_family() -> str:
    """Return 'apt', 'dnf', 'pacman', 'zypper', or 'unknown'."""
    os_release = Path("/etc/os-release")
    text = ""
    if os_release.exists():
        try:
            text = os_release.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            pass
    if any(k in text for k in ("ubuntu", "debian", "pop", "mint")):
        return "apt"
    if any(k in text for k in ("fedora", "rhel", "centos", "rocky", "almalinux")):
        return "dnf"
    if any(k in text for k in ("arch", "manjaro", "endeavouros")):
        return "pacman"
    if any(k in text for k in ("opensuse", "suse", "sles")):
        return "zypper"
    for tool in ("apt-get", "dnf", "pacman", "zypper"):
        if shutil.which(tool):
            return "apt" if tool == "apt-get" else tool
    return "unknown"


def _pkg_install_hint(family: str, pkg_map: dict[str, str]) -> str:
    return pkg_map.get(family) or pkg_map["apt"]


def _run_cmd(args: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode, out
    except FileNotFoundError:
        return 127, f"{args[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, f"{args[0]}: timed out after {timeout}s"
    except Exception as exc:
        return 1, str(exc)


def run_doctor(
    config: RigpodConfig,
    *,
    run_gpu_container_test: bool = True,
) -> list[CheckResult]:
    """Run all host checks without ever invoking sudo."""
    family = detect_distro_family()
    results: list[CheckResult] = []

    # 1. Docker CLI & Daemon
    docker_bin = shutil.which("docker")
    docker_ok = False
    docker_root_dir: str | None = None
    is_rootless = False

    if not docker_bin:
        results.append(
            CheckResult(
                name="Docker Engine",
                status="fail",
                detail="docker CLI not found in PATH",
                fix=_pkg_install_hint(
                    family,
                    {
                        "apt": "Install Docker Engine: https://docs.docker.com/engine/install/ubuntu/ then `sudo usermod -aG docker $USER`",
                        "dnf": "sudo dnf install -y docker-ce docker-ce-cli containerd.io && sudo systemctl enable --now docker && sudo usermod -aG docker $USER",
                        "pacman": "sudo pacman -S docker && sudo systemctl enable --now docker && sudo usermod -aG docker $USER",
                        "zypper": "sudo zypper install -y docker && sudo systemctl enable --now docker && sudo usermod -aG docker $USER",
                    },
                ),
            )
        )
    else:
        rc, out = _run_cmd(
            ["docker", "info", "--format", "{{.ServerVersion}}|{{.DockerRootDir}}|{{.SecurityOptions}}"]
        )
        if rc != 0:
            results.append(
                CheckResult(
                    name="Docker Engine",
                    status="fail",
                    detail=f"Cannot talk to Docker daemon: {out.splitlines()[0] if out else rc}",
                    fix=(
                        "Ensure Docker is running (`sudo systemctl enable --now docker`) and your user is in the docker group "
                        "(`sudo usermod -aG docker $USER`, then log out and back in)."
                    ),
                )
            )
        else:
            parts = out.splitlines()[-1].split("|")
            ver = parts[0] if len(parts) > 0 else "unknown"
            docker_root_dir = parts[1] if len(parts) > 1 and parts[1] else None
            sec_opts = parts[2] if len(parts) > 2 else ""
            is_rootless = "rootless" in sec_opts.lower()
            docker_ok = True
            results.append(
                CheckResult(
                    name="Docker Engine",
                    status="ok",
                    detail=f"Docker {ver} reachable (root={docker_root_dir or 'unknown'})",
                )
            )

    # 2. Rootless Docker warning
    if docker_ok:
        if is_rootless:
            results.append(
                CheckResult(
                    name="Docker mode",
                    status="warn",
                    detail="Rootless Docker detected; rigpod v1 targets rootful Docker (GPU/CDI support may differ).",
                    fix="Switch to rootful Docker context (`docker context use default`) if GPU containers fail.",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Docker mode",
                    status="ok",
                    detail="Rootful Docker daemon",
                )
            )

    # 3. NVIDIA driver
    smi_bin = shutil.which("nvidia-smi")
    driver_ok = False
    first_gpu_uuid: str | None = None
    if not smi_bin:
        results.append(
            CheckResult(
                name="NVIDIA driver",
                status="warn",
                detail="nvidia-smi not found (CPU-only pods will still work; GPU pods require an NVIDIA driver).",
                fix=_pkg_install_hint(
                    family,
                    {
                        "apt": "sudo ubuntu-drivers install  # or install nvidia-driver-550+ via apt",
                        "dnf": "Install NVIDIA driver via RPM Fusion or NVIDIA CUDA repo",
                        "pacman": "sudo pacman -S nvidia nvidia-utils",
                        "zypper": "Install NVIDIA driver via openSUSE NVIDIA repo",
                    },
                ),
            )
        )
    else:
        rc, out = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,uuid",
                "--format=csv,noheader",
            ]
        )
        if rc != 0 or not out:
            results.append(
                CheckResult(
                    name="NVIDIA driver",
                    status="fail",
                    detail=f"nvidia-smi failed: {out or rc}",
                    fix="Check kernel module (`dmesg | grep -i nvidia`) or reboot after driver update.",
                )
            )
        else:
            driver_ok = True
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                cols = [c.strip() for c in lines[0].split(",")]
                if len(cols) >= 4:
                    first_gpu_uuid = cols[3]
            results.append(
                CheckResult(
                    name="NVIDIA driver",
                    status="ok",
                    detail=f"{len(lines)} GPU(s): {'; '.join(lines)}",
                )
            )

    # 4. NVIDIA Container Toolkit
    ctk_bin = shutil.which("nvidia-ctk")
    if driver_ok:
        if not ctk_bin:
            results.append(
                CheckResult(
                    name="NVIDIA Container Toolkit",
                    status="fail",
                    detail="nvidia-ctk not found",
                    fix=_pkg_install_hint(
                        family,
                        {
                            "apt": "sudo apt-get install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker",
                            "dnf": "sudo dnf install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker",
                            "pacman": "sudo pacman -S nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker",
                            "zypper": "sudo zypper install -y nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker",
                        },
                    ),
                )
            )
        else:
            rc, out = _run_cmd(["nvidia-ctk", "--version"])
            first_line = out.splitlines()[0] if out else "installed"
            results.append(
                CheckResult(
                    name="NVIDIA Container Toolkit",
                    status="ok" if rc == 0 else "warn",
                    detail=first_line,
                )
            )

    # 5. CDI specs
    cdi_uuids = detect_cdi_gpu_uuids()
    if driver_ok:
        if cdi_uuids:
            results.append(
                CheckResult(
                    name="NVIDIA CDI",
                    status="ok",
                    detail=f"CDI GPU specs available ({len(cdi_uuids)} UUID(s))",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="NVIDIA CDI",
                    status="warn",
                    detail="No CDI spec found in /var/run/cdi or /etc/cdi (will fall back to Docker NVIDIA runtime; containers may lose GPU access after systemd daemon-reload).",
                    fix="sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml",
                )
            )

    # 6. Real GPU container test (uses an already-pulled CUDA/PyTorch image if present, never pulls silently)
    if driver_ok and docker_ok and run_gpu_container_test:
        rc_imgs, imgs_out = _run_cmd(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"])
        test_img = None
        if rc_imgs == 0:
            for line in imgs_out.splitlines():
                ln = line.strip()
                if not ln or "<none>" in ln:
                    continue
                if any(k in ln.lower() for k in ("cuda", "pytorch", "nvidia")):
                    test_img = ln
                    break
        if not test_img:
            results.append(
                CheckResult(
                    name="GPU container smoke test",
                    status="warn",
                    detail="Skipped: no local CUDA/PyTorch image found (doctor does not pull images automatically).",
                    fix="Pull a base image once: `docker pull nvidia/cuda:12.4.1-base-ubuntu22.04` then re-run `rigpod doctor`.",
                )
            )
        else:
            if cdi_uuids and first_gpu_uuid and first_gpu_uuid in cdi_uuids:
                gpu_flags = ["--device", f"nvidia.com/gpu={first_gpu_uuid}"]
                mode_label = "CDI"
            else:
                gpu_flags = ["--gpus", "all"]
                mode_label = "legacy --gpus"
            rc_gpu, gpu_out = _run_cmd(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull",
                    "never",
                    "--network",
                    "none",
                    *gpu_flags,
                    test_img,
                    "nvidia-smi",
                    "-L",
                ],
                timeout=20,
            )
            if rc_gpu == 0 and "GPU" in gpu_out:
                results.append(
                    CheckResult(
                        name="GPU container smoke test",
                        status="ok",
                        detail=f"Passed ({mode_label}, image={test_img}): {gpu_out.splitlines()[-1]}",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name="GPU container smoke test",
                        status="fail",
                        detail=f"Failed ({mode_label}, image={test_img}): {gpu_out.splitlines()[-1] if gpu_out else rc_gpu}",
                        fix="Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo systemctl restart docker`.",
                    )
                )

    # 7. Disk space (data root + docker root)
    data_disk = get_disk_capacity(config.data_root)
    if data_disk.freeGb < config.min_free_disk_gb:
        results.append(
            CheckResult(
                name="Data root disk space",
                status="fail",
                detail=f"{data_disk.path}: {data_disk.freeGb} GB free (< {config.min_free_disk_gb} GB min)",
                fix="Free disk space or set `data_root` to a larger volume in ~/.config/rigpod/config.toml.",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Data root disk space",
                status="ok",
                detail=f"{data_disk.path}: {data_disk.freeGb} GB free / {data_disk.totalGb} GB total",
            )
        )

    if docker_root_dir:
        try:
            d_disk = get_disk_capacity(Path(docker_root_dir))
            st = "ok" if d_disk.freeGb >= config.min_free_disk_gb else "warn"
            results.append(
                CheckResult(
                    name="Docker root disk space",
                    status=st,
                    detail=f"{d_disk.path}: {d_disk.freeGb} GB free / {d_disk.totalGb} GB total",
                    fix="Run `docker system prune` to reclaim unused images/containers." if st != "ok" else None,
                )
            )
        except OSError:
            pass

    # 8. SELinux
    selinux = is_selinux_enforcing()
    results.append(
        CheckResult(
            name="SELinux",
            status="ok",
            detail=(
                "Enforcing (rigpod will automatically apply :Z relabeling to managed pod workspaces only)"
                if selinux
                else "Disabled or permissive"
            ),
        )
    )

    # 9. systemd user service & lingering
    if shutil.which("loginctl"):
        user = os.environ.get("USER") or ""
        rc_l, out_l = _run_cmd(["loginctl", "show-user", user, "-p", "Linger"])
        if rc_l == 0 and "Linger=yes" in out_l:
            results.append(
                CheckResult(
                    name="systemd user lingering",
                    status="ok",
                    detail="Linger=yes (rigpod user service will survive logout and start at boot)",
                )
            )
        else:
            results.append(
                CheckResult(
                    name="systemd user lingering",
                    status="warn",
                    detail="Linger is not enabled; systemd user service will stop when you log out.",
                    fix=f"sudo loginctl enable-linger {user or '$USER'}",
                )
            )
    else:
        results.append(
            CheckResult(
                name="systemd user lingering",
                status="warn",
                detail="systemd/loginctl not detected; run `rigpod serve` directly in the foreground or under your supervisor.",
            )
        )

    # 10. rigpod service socket status
    if config.socket_path.exists():
        results.append(
            CheckResult(
                name="rigpod service",
                status="ok",
                detail=f"Socket present at {config.socket_path}",
            )
        )
    else:
        results.append(
            CheckResult(
                name="rigpod service",
                status="warn",
                detail=f"Not running (no socket at {config.socket_path})",
                fix="Run `rigpod serve` or `rigpod install-service && systemctl --user enable --now rigpod`.",
            )
        )

    # 11. Serverless bridge & firewall advisory (for SDK mode callbacks)
    if docker_ok:
        rc_net, _ = _run_cmd(["docker", "network", "inspect", config.serverless_network_name])
        ufw_bin = shutil.which("ufw")
        ufw_note = ""
        if ufw_bin:
            rc_ufw, out_ufw = _run_cmd(["ufw", "status"])
            if rc_ufw == 0 and "status: active" in out_ufw.lower():
                ufw_note = (
                    f" (UFW is active; if SDK-mode serverless workers cannot reach callback port "
                    f"{config.serverless_callback_port}, allow traffic on interface {config.serverless_bridge_name}: "
                    f"`sudo ufw allow in on {config.serverless_bridge_name} to {config.serverless_gateway} port {config.serverless_callback_port} proto tcp`)"
                )
        results.append(
            CheckResult(
                name="Serverless bridge",
                status="ok",
                detail=(
                    f"Network {config.serverless_network_name} ({config.serverless_bridge_name}, "
                    f"{config.serverless_subnet}) {'present' if rc_net == 0 else 'will be created on demand'}{ufw_note}"
                ),
            )
        )

    return results
