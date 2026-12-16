"""Laptop setup instructions for reaching this host over Tailscale (`rigpod remote-setup`).

Read and print only: never runs sudo, changes Tailscale settings, or edits SSH or agent config.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import ipaddress
import json
import os
import pwd
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_ALIAS = "gpu"
HOST_KEY_DIR = Path("/etc/ssh")

# Every printed value ends up in an SSH config file or a shell command on the user's laptop, so
# these reject whitespace, quotes, `%` (an ssh_config token) and leading hyphens (an ssh option).
_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_USER_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")
_PATH_RE = re.compile(r"/[A-Za-z0-9_./+@-]+")
_DNS_LABEL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


class RemoteSetupError(Exception):
    """Remote setup cannot continue; `fix` tells the user what to do."""

    def __init__(self, message: str, fix: str) -> None:
        super().__init__(message)
        self.fix = fix


@dataclass
class RemoteTarget:
    """How a laptop reaches this host."""

    alias: str
    hostname: str
    user: str
    rigpod_path: str
    ipv4: str | None = None
    key_expiry: datetime | None = None
    tailscale_ssh: bool = False
    host_keys: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _run(args: list[str], timeout: int = 10) -> tuple[int, str]:
    """Run a command and return (exit code, stdout). stderr is dropped to keep JSON parseable."""
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""
    return proc.returncode, proc.stdout


def _validated(pattern: re.Pattern[str], value: str, what: str, fix: str) -> str:
    if not pattern.fullmatch(value):
        raise RemoteSetupError(f"{what} {value!r} contains unsupported characters.", fix)
    return value


def _is_dns_name(name: str) -> bool:
    return 0 < len(name) <= 253 and all(_DNS_LABEL_RE.fullmatch(p) for p in name.split("."))


def _read_status() -> dict[str, Any]:
    if not shutil.which("tailscale"):
        raise RemoteSetupError(
            "Tailscale is not installed on this machine.",
            "curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up",
        )
    rc, out = _run(["tailscale", "status", "--json"])
    try:
        status = json.loads(out) if rc == 0 else None
    except json.JSONDecodeError:
        status = None
    if not isinstance(status, dict):
        raise RemoteSetupError(
            "Could not read Tailscale's status.", "sudo systemctl enable --now tailscaled"
        )
    state = status.get("BackendState")
    if state == "NeedsMachineAuth":
        raise RemoteSetupError(
            "This machine is waiting for approval.",
            "Approve it at https://login.tailscale.com/admin/machines",
        )
    if state != "Running":
        raise RemoteSetupError(f"Tailscale is not connected (state: {state}).", "sudo tailscale up")
    return status


def _parse_key_expiry(raw: Any) -> datetime | None:
    """Return the expiry, or None when disabled (missing, null, or Go's zero time)."""
    if not isinstance(raw, str):
        return None
    try:
        expiry = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if expiry.year <= 1:
        return None
    return expiry if expiry.tzinfo else expiry.replace(tzinfo=UTC)


def _pick_addresses(status: dict[str, Any], self_node: dict[str, Any]) -> tuple[str, str | None]:
    """Return (HostName to use, IPv4 address if any), preferring the MagicDNS name."""
    ips = []
    for raw in self_node.get("TailscaleIPs") or []:
        try:
            ips.append(ipaddress.ip_address(raw))
        except ValueError:
            continue
    ipv4 = next((str(ip) for ip in ips if ip.version == 4), None)

    name = str(self_node.get("DNSName") or "").rstrip(".")
    if (status.get("CurrentTailnet") or {}).get("MagicDNSEnabled") and _is_dns_name(name):
        return name, ipv4
    if ips:
        return ipv4 or str(ips[0]), ipv4
    raise RemoteSetupError(
        "Tailscale reported no usable name or address for this machine.",
        "Check it at https://login.tailscale.com/admin/machines",
    )


def _host_key_fingerprints() -> list[str]:
    """SHA256 fingerprints of this server's SSH host keys, formatted as `ssh` shows them."""
    fingerprints = []
    for path in sorted(HOST_KEY_DIR.glob("ssh_host_*_key.pub")):
        try:
            kind, blob = path.read_text(encoding="ascii").split()[:2]
            digest = hashlib.sha256(base64.b64decode(blob, validate=True)).digest()
        except (OSError, ValueError, binascii.Error):
            continue
        name = kind.removeprefix("ssh-").split("-")[0].upper()
        fingerprints.append(f"{name} SHA256:{base64.b64encode(digest).decode().rstrip('=')}")
    return fingerprints


def inspect_remote_target(alias: str | None, configured_alias: str | None) -> RemoteTarget:
    """Work out how a laptop reaches this host, or raise RemoteSetupError."""
    chosen = _validated(
        _ALIAS_RE,
        alias or configured_alias or DEFAULT_ALIAS,
        "SSH alias",
        "Pass a simple name, for example: rigpod remote-setup --alias gpu",
    )
    status = _read_status()
    self_node = status.get("Self") or {}
    hostname, ipv4 = _pick_addresses(status, self_node)

    # Non-interactive SSH does not have ~/.local/bin on PATH, so the laptop needs the full path.
    found = shutil.which("rigpod")
    rigpod_path = os.path.abspath(found) if found else str(Path.home() / ".local/bin/rigpod")

    rc, ssh_pref = _run(["tailscale", "get", "ssh"])  # fails on older versions: treated as off
    target = RemoteTarget(
        alias=chosen,
        hostname=hostname,
        user=_validated(
            _USER_RE, pwd.getpwuid(os.getuid()).pw_name, "Username", "Write the SSH entry by hand."
        ),
        rigpod_path=_validated(
            _PATH_RE, rigpod_path, "rigpod path", "Install rigpod under a path without spaces."
        ),
        ipv4=ipv4,
        key_expiry=_parse_key_expiry(self_node.get("KeyExpiry")),
        tailscale_ssh=rc == 0 and ssh_pref.strip() == "true",
        host_keys=_host_key_fingerprints(),
    )
    target.notes = _notes(target, configured_alias)
    return target


def _notes(target: RemoteTarget, configured_alias: str | None) -> list[str]:
    notes = []
    if target.key_expiry:
        expired = target.key_expiry <= datetime.now(UTC)
        verb = "expired" if expired else "expires"
        notes.append(
            f"This server's Tailscale key {verb} on {target.key_expiry:%Y-%m-%d}. Remote access "
            "stops then until you sign in again.\n"
            "If you trust this server, you can disable its key expiry at\n"
            "https://login.tailscale.com/admin/machines"
        )
    if target.tailscale_ssh:
        notes.append(
            "Tailscale SSH is on. By default it asks for a browser sign-in on new connections\n"
            "every 12 hours, which an agent cannot complete.\n"
            "If step 4 keeps working for you, leave it alone. Otherwise:\n"
            "  a. First check that your SSH key works using this server's local network address,\n"
            "     or have a keyboard and screen attached. Testing over Tailscale does not count.\n"
            "  b. Keep one session open and run: sudo tailscale set --ssh=false"
        )
    if configured_alias != target.alias:
        notes.append(
            f'To show this alias in pod connection commands, set ssh_host = "{target.alias}" in\n'
            "rigpod's config.toml and run: systemctl --user restart rigpod"
        )
    return notes


def render_instructions(target: RemoteTarget) -> str:
    """Render the laptop steps as plain text."""
    fallback = ""
    if target.ipv4 and target.ipv4 != target.hostname:
        fallback = f"\n   If that name does not resolve on your laptop, use {target.ipv4} instead.\n"
    if target.host_keys:
        check = "Continue only if the key fingerprint it shows is one of these:\n\n" + "\n".join(
            f"     {key}" for key in target.host_keys
        )
    else:
        check = (
            "Continue only if the key fingerprint it shows matches one printed on this server by:\n\n"
            "     for key in /etc/ssh/ssh_host_*_key.pub; do ssh-keygen -lf \"$key\"; done"
        )
    text = f"""\
This server is on Tailscale as {target.hostname}

Do these steps on your laptop:

1. Install Tailscale and sign in with the same account:
   https://tailscale.com/download

2. Open ~/.ssh/config (Windows: %USERPROFILE%\\.ssh\\config).
   If it already has a "{target.alias}" entry, change only its HostName.
   Otherwise add this above any "Host *" section:

Host {target.alias}
    HostName {target.hostname}
    User {target.user}
    ServerAliveInterval 30
    ServerAliveCountMax 3
{fallback}
3. Connect once, then type exit:

ssh {target.alias}

   {check}

4. Check that an agent can connect. This must work without asking you anything:

ssh -o BatchMode=yes -T {target.alias} {target.rigpod_path} capacity

5. If your agent is not connected to rigpod yet, add it. For Claude Code:

claude mcp add --transport stdio rigpod -- ssh -T {target.alias} {target.rigpod_path} mcp

   Other agents: https://github.com/adithyakanchan/rigpod#connecting-ai-agents-mcp
"""
    for note in target.notes:
        text += "\nNote: " + note.replace("\n", "\n      ") + "\n"
    return text
