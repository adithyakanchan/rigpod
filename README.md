# rigpod

Use your own Linux GPU machine the way you would use a rented cloud GPU. An AI agent or a person creates a pod, runs a GPU job in it, watches progress, copies results out, and cleans up.

Inspired by the official RunPod MCP server, with a local control plane backed by Docker Engine, NVIDIA Container Toolkit (CDI or legacy runtime), NVML, and SQLite.

## Architecture

```
agent on another machine --stdio over SSH--> rigpod mcp --+
agent on the GPU machine --stdio-----------> rigpod mcp --+--> Unix socket --> rigpod service
person ------------------------------------> rigpod CLI --+                    |- SQLite + reconciler
                                                                               |- NVML
                                                                               '- Docker Engine API
```

- **No network port or token in v1**: `rigpod serve` listens only on a private Unix socket (`0600` inside a `0700` directory). Remote agents connect via `ssh <host> rigpod mcp`.
- **Safe GPU management**: exclusive GPU reservations by UUID in SQLite, CDI (`nvidia.com/gpu=<UUID>`) preferred when available, CPU pods forced to `NVIDIA_VISIBLE_DEVICES=void`, post-start GPU health probe.
- **Reliable long GPU jobs**: `exec-pod` is capped at 25 seconds with process-group cleanup on timeout; `start-process` launches detached process-group jobs that survive `rigpod serve` restarts and can be inspected or stopped (`TERM` → grace → `KILL`) with PID start-time verification.

## Requirements

- Linux host with rootful Docker Engine (`docker` accessible to your user)
- For GPU pods: NVIDIA driver + NVIDIA Container Toolkit (`nvidia-ctk`)
- `uv` (or Python 3.12+)

### Linux support

| Host | Status |
|---|---|
| Ubuntu 22.04 LTS, RTX 3090 24 GB, Docker 29, Driver 580 | Tested |
| Ubuntu 24.04, Debian 12, Fedora, Arch, openSUSE (rootful Docker + NVIDIA) | Expected to work |
| Rootless Docker, Podman, AMD ROCm | Planned (not in v1) |

Run `rigpod doctor` on your GPU host to verify Docker, NVIDIA driver, Container Toolkit, CDI, real GPU container access, disk space, SELinux, and systemd user lingering. `rigpod doctor` prints exact remediation commands for your distro and never runs `sudo`.

## Quick start (on your Linux GPU machine)

```bash
# Install with uv
uv tool install --from . rigpod
# Or run from checkout
uv sync --python 3.12

# Verify host prerequisites
rigpod doctor

# Optional: configure data root (e.g. a larger SSD) in ~/.config/rigpod/config.toml
mkdir -p ~/.config/rigpod
cat > ~/.config/rigpod/config.toml <<'EOF'
data_root = "/mnt/data/rigpod"
ssh_host = "gpu"
EOF

# Start the service in the foreground or install as a systemd user service
rigpod serve
# Or:
rigpod install-service
systemctl --user enable --now rigpod
```

## Connecting agents (MCP over SSH or local stdio)

`rigpod` does not edit your agent config files automatically. Add the snippet below for your client (replace `gpu` with your SSH host alias, or use `command: "rigpod", args: ["mcp"]` if running the agent directly on the GPU machine). If `uv tool install` placed `rigpod` in `~/.local/bin` and non-interactive SSH does not include it in `PATH`, use `~/.local/bin/rigpod` instead of `rigpod`.

### Claude Code

```bash
claude mcp add --transport stdio rigpod -- ssh -T gpu rigpod mcp
```

Or in `.mcp.json`:

```json
{
  "mcpServers": {
    "rigpod": {
      "command": "ssh",
      "args": ["-T", "gpu", "rigpod", "mcp"]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.rigpod]
command = "ssh"
args = ["-T", "gpu", "rigpod", "mcp"]
```

### Gemini CLI (`~/.gemini/settings.json`)

```json
{
  "mcpServers": {
    "rigpod": {
      "command": "ssh",
      "args": ["-T", "gpu", "rigpod", "mcp"]
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "rigpod": {
      "command": "ssh",
      "args": ["-T", "gpu", "rigpod", "mcp"]
    }
  }
}
```

### Agent Skill (`SKILL.md`)

Copy `skill/rigpod/SKILL.md` into your agent's skill directory:
- Claude Code: `~/.claude/skills/rigpod/SKILL.md`
- Codex: `~/.codex/skills/rigpod/SKILL.md`
- Gemini / Antigravity: `~/.gemini/skills/rigpod/SKILL.md`

## Step 1 MCP Tools (13)

- **Capacity**: `get-capacity`
- **Pods**: `create-pod`, `list-pods`, `get-pod`, `start-pod`, `stop-pod`, `delete-pod`
- **Short commands & logs**: `exec-pod`, `stream-pod-logs`
- **Long-running GPU jobs**: `start-process`, `list-processes`, `get-process`, `stop-process`

## CLI

```bash
rigpod doctor
rigpod capacity
rigpod pods list
rigpod pods create --name train --image pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime --gpu-count 1 --keep-alive
rigpod pods get <pod-id>
rigpod exec <pod-id> -- nvidia-smi
rigpod ps start <pod-id> -- python3 /workspace/train.py
rigpod ps get <pod-id> <process-id>
rigpod ps stop <pod-id> <process-id>
rigpod shell <pod-id>
rigpod cp <pod-id>:/workspace/model.pt ./model.pt
rigpod pods stop <pod-id>
rigpod pods delete <pod-id>
```

## Security model

Anyone who can invoke `rigpod` effectively controls Docker containers on the GPU host, so the security boundary is the owner's OS/SSH login. Within that boundary:

- The service listens only on a `0600` Unix socket in a `0700` directory.
- Pods are never privileged, get no host namespaces, cannot mount the Docker or rigpod socket, and reject caller-supplied devices/capabilities/sysctls/`NVIDIA_VISIBLE_DEVICES`.
- Only each pod's private `/workspace` is mounted (owner-configured read-only/read-write extra mounts are allowed only in `config.toml`).
- Job logs and exit codes live inside the container and are read strictly through Docker, never by opening host paths.
- Environment values are redacted in all read responses.
- Containers share the host kernel; `rigpod` is not a sandbox for hostile code.
