"""Tests for `rigpod remote-setup`. Never calls a real `tailscale`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from rigpod import remote
from rigpod.cli import main

NAME = "my-server.example-tailnet.ts.net"


class FakeHost:
    """Mutable stand-in for the server's Tailscale install."""

    def __init__(self) -> None:
        self.paths: dict[str, str | None] = {
            "tailscale": "/usr/bin/tailscale",
            "rigpod": "/home/alice/.local/bin/rigpod",
        }
        self.user = "alice"
        self.ssh_host: str | None = "gpu"
        self.status_result: tuple[int, str] | None = None
        self.ssh_result = (0, "false\n")
        self.status: dict[str, Any] = {
            "BackendState": "Running",
            "CurrentTailnet": {"MagicDNSEnabled": True},
            "Self": {
                "DNSName": f"{NAME}.",
                "TailscaleIPs": ["fd7a:115c:a1e0::1", "100.64.0.1"],
            },
        }

    def run(self, args: list[str], timeout: int = 10) -> tuple[int, str]:
        if args == ["tailscale", "status", "--json"]:
            return self.status_result or (0, json.dumps(self.status))
        if args == ["tailscale", "get", "ssh"]:
            return self.ssh_result
        raise AssertionError(f"unexpected command: {args}")


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> FakeHost:
    fake = FakeHost()
    monkeypatch.setattr(remote, "_run", fake.run)
    monkeypatch.setattr(remote.shutil, "which", lambda name: fake.paths.get(name))
    monkeypatch.setattr(remote, "HOST_KEY_DIR", Path("/nonexistent"))
    monkeypatch.setattr(remote.pwd, "getpwuid", lambda _uid: SimpleNamespace(pw_name=fake.user))
    return fake


@pytest.fixture
def invoke(host: FakeHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RIGPOD_SSH_HOST", raising=False)

    def _invoke(*args: str):
        cfg = tmp_path / "config.toml"
        cfg.write_text(f"ssh_host = {json.dumps(host.ssh_host)}\n" if host.ssh_host else "")
        return CliRunner().invoke(main, ["--config", str(cfg), "remote-setup", *args])

    return _invoke


def test_healthy_host_prints_ready_to_use_steps(invoke):
    result = invoke()
    assert result.exit_code == 0
    assert f"Host gpu\n    HostName {NAME}\n    User alice\n" in result.output
    assert (
        "\nssh -o BatchMode=yes -T gpu /home/alice/.local/bin/rigpod capacity\n" in result.output
    )
    assert "use 100.64.0.1 instead" in result.output
    assert "Note:" not in result.output


@pytest.mark.parametrize(
    ("state", "fix"),
    [
        ("NeedsMachineAuth", "Approve it"),
        ("NeedsLogin", "sudo tailscale up"),
        ("Stopped", "sudo tailscale up"),
        (None, "sudo tailscale up"),
    ],
)
def test_not_connected_fails_without_laptop_steps(host, invoke, state, fix):
    host.status["BackendState"] = state
    result = invoke()
    assert result.exit_code == 1
    assert fix in result.output
    assert "HostName" not in result.output


def test_not_installed(host, invoke):
    host.paths["tailscale"] = None
    result = invoke()
    assert result.exit_code == 1
    assert "install.sh" in result.output


@pytest.mark.parametrize("status_result", [(1, ""), (0, "not json"), (0, "[]"), (0, "")])
def test_unreadable_status(host, invoke, status_result):
    host.status_result = status_result
    result = invoke()
    assert result.exit_code == 1
    assert "enable --now tailscaled" in result.output


@pytest.mark.parametrize("tailnet", [None, {"MagicDNSEnabled": False}])
def test_without_magicdns_uses_ipv4_even_when_ipv6_is_first(host, invoke, tailnet):
    host.status["CurrentTailnet"] = tailnet
    result = invoke()
    assert result.exit_code == 0
    assert "HostName 100.64.0.1\n" in result.output
    assert "does not resolve" not in result.output


@pytest.mark.parametrize("self_node", [None, {}, {"DNSName": "", "TailscaleIPs": None}])
def test_no_name_or_address(host, invoke, self_node):
    host.status["Self"] = self_node
    result = invoke()
    assert result.exit_code == 1
    assert "no usable name or address" in result.output


@pytest.mark.parametrize("raw", [None, "0001-01-01T00:00:00Z", "garbage"])
def test_disabled_key_expiry_has_no_note(host, invoke, raw):
    host.status["Self"]["KeyExpiry"] = raw
    assert "Tailscale key" not in invoke().output


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2999-06-12T08:50:11Z", "key expires on 2999-06-12"),
        ("2001-06-12T08:50:11.123456789Z", "key expired on 2001-06-12"),
    ],
)
def test_key_expiry_note(host, invoke, raw, expected):
    host.status["Self"]["KeyExpiry"] = raw
    result = invoke()
    assert result.exit_code == 0
    assert expected in result.output


def test_tailscale_ssh_note_warns_about_lockout(host, invoke):
    host.ssh_result = (0, "true\n")
    output = invoke().output
    assert "Tailscale SSH is on" in output
    assert output.index("local network address") < output.index("--ssh=false")


def test_tailscale_ssh_unknown_on_older_versions(host, invoke):
    host.ssh_result = (1, "true")
    assert "Tailscale SSH is on" not in invoke().output


def test_alias_precedence_and_config_note(host, invoke):
    assert "Host gpu\n" in invoke().output
    overridden = invoke("--alias", "box").output
    assert "Host box\n" in overridden
    assert 'ssh_host = "box"' in overridden
    host.ssh_host = None
    assert 'ssh_host = "gpu"' in invoke().output


@pytest.mark.parametrize("bad", ["-V", "a b", "a\nProxyCommand x", "a%h", "a'b", "a;b", "gpu\n"])
def test_unsafe_alias_rejected_from_flag_and_config(host, invoke, bad):
    assert invoke(f"--alias={bad}").exit_code == 1
    host.ssh_host = bad
    result = invoke()
    assert result.exit_code == 1
    assert "HostName" not in result.output


@pytest.mark.parametrize("bad", ["-root", "a b", "a\nProxyCommand x", "a%h", "alice\n"])
def test_unsafe_username_rejected(host, invoke, bad):
    host.user = bad
    assert invoke().exit_code == 1


def test_unsafe_rigpod_path_rejected(host, invoke):
    host.paths["rigpod"] = "/home/my user/bin/rigpod"
    assert invoke().exit_code == 1


@pytest.mark.parametrize("bad", ["-x.ts.net", "a%h.ts.net", "a\nProxyCommand x", "a b.ts.net"])
def test_unsafe_dns_name_falls_back_to_address(host, invoke, bad):
    host.status["Self"]["DNSName"] = bad
    assert "HostName 100.64.0.1\n" in invoke().output


def test_run_keeps_stderr_out_and_survives_failures(monkeypatch):
    rc, out = remote._run(["sh", "-c", "echo warning >&2; echo '{}'"])
    assert (rc, out.strip()) == (0, "{}")
    assert remote._run(["rigpod-no-such-command"]) == (1, "")

    def _timeout(*_a, **_k):
        raise subprocess.TimeoutExpired("tailscale", 10)

    monkeypatch.setattr(remote.subprocess, "run", _timeout)
    assert remote._run(["tailscale"]) == (1, "")


def test_host_key_fingerprints_are_shown_for_first_connection(
    invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out = invoke().output
    assert "ssh-keygen -lf" in out  # keys unreadable: explain how to look them up

    # Key and fingerprint pair produced by `ssh-keygen -lf`.
    (tmp_path / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHpRXAg4jRK6h8IFZCJsw6HVsHNaV8MLRkstZjN8fIaY root@server\n")
    (tmp_path / "ssh_host_rsa_key.pub").write_text("ssh-rsa not-base64!\n")
    monkeypatch.setattr(remote, "HOST_KEY_DIR", tmp_path)
    out = invoke().output
    assert "ED25519 SHA256:lxBsZa2XrlU7CU4Bl3bpL0CpeRJe80OyRggUYv6cxd0\n" in out
    assert "ssh-keygen" not in out and "RSA" not in out
