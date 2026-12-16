"""Tests for `rigpod doctor` diagnostics."""

from __future__ import annotations

from pathlib import Path

from rigpod.config import RigpodConfig
from rigpod.doctor import detect_distro_family, run_doctor


def test_doctor_runs_without_sudo_and_returns_structured_checks(tmp_path: Path):
    cfg = RigpodConfig(
        data_root=tmp_path / "data",
        socket_path=tmp_path / "run" / "rigpod.sock",
    )
    cfg.ensure_dirs()
    results = run_doctor(cfg, run_gpu_container_test=False)
    names = {r.name for r in results}
    assert "Docker Engine" in names
    assert "NVIDIA driver" in names
    assert "Data root disk space" in names
    assert "SELinux" in names
    assert "rigpod service" in names
    assert detect_distro_family() in ("apt", "dnf", "pacman", "zypper", "unknown")
