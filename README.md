# rigpod

Turn your own Linux GPU machine into a local cloud-style GPU pod host for AI agents and developers. Create isolated GPU or CPU pods, run long-lived training and inference jobs, monitor logs, share datasets via persistent volumes, copy artifacts out, and clean up—over MCP or CLI.

## Why rigpod?

- **Local control plane, zero cloud lock-in**: Runs directly on your Linux machine using Docker Engine, NVIDIA Container Toolkit (CDI preferred, legacy runtime fallback), NVML, and SQLite.
- **Built for AI agents and humans**: Ships with a 38-tool MCP stdio server (`rigpod mcp`), a full CLI (`rigpod`), a host diagnostics tool (`rigpod doctor`), and a standard `SKILL.md` workflow guide.
- **Safe remote access over SSH**: The management API listens **only** on a private `0600` Unix domain socket inside a `0700` directory, never on a network port, so there is no bearer token to manage. Remote machines connect through `ssh -T <host> '~/.local/bin/rigpod' mcp`.
- **Reliable long GPU jobs**: `exec-pod` is capped at 25 seconds with full process-group cleanup on timeout; `start-process` launches detached process-group jobs that survive `rigpod serve` restarts and stop cleanly (`TERM` → grace → `KILL`) with `/proc/<pid>/stat` start-time verification.
- **Full convenience & local serverless layer**: Exclusive or opt-in shared GPU scheduling, FIFO GPU queue, timed auto-stop, live/recreate `update-pod`, optional SSH and Jupyter access, reusable templates, shared persistent volumes, encrypted secrets, private container registries, and **scale-to-zero local serverless endpoints** (`http` and `sdk` worker modes) with automatic idle-worker GPU preemption.

## How rigpod compares

rigpod is for one Linux GPU machine that you and your AI agents use like a personal RunPod. If you need more than that, an established tool is probably a better fit:

| If you need… | Consider |
|---|---|
| Several GPU servers, a team, or bursting into cloud GPUs | [dstack](https://github.com/dstackai/dstack) or [SkyPilot](https://github.com/skypilot-org/skypilot). Both can use your own servers over SSH alongside cloud providers. |
| Serving LLMs from a pool of GPUs behind an OpenAI-compatible API | [GPUStack](https://github.com/gpustack/gpustack) |
| Rented cloud GPUs | [RunPod](https://www.runpod.io/) or another GPU cloud |

Where rigpod differs:

- **One machine, little setup.** Docker and a user-level systemd service are enough. There is no Kubernetes, separate control server, gateway, or passwordless `sudo`.
- **Agents call it directly.** The MCP server gives agents typed tools for pods, processes, volumes, secrets and endpoints, so they don't have to drive a CLI.
- **A RunPod-style workflow.** Pods, templates and volumes work much like RunPod's, and serverless endpoints can run unmodified [RunPod SDK](https://github.com/runpod/runpod-python) workers (`sdk` mode).
- **Built for sharing one GPU.** New pods can wait in a first-in, first-out queue for a busy GPU, and idle serverless workers give up the GPU when a pod needs it.
- **No network-facing management API.** It listens on a private Unix socket, and remote machines reach it over SSH.

## Architecture

![rigpod Architecture](docs/architecture.png)

*Editable Excalidraw source: [`docs/architecture.excalidraw`](docs/architecture.excalidraw).*

## Requirements

On the **Linux GPU host**:
- Rootful Docker Engine (`docker` usable by your non-root user via the `docker` group)
- For GPU pods: NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (`nvidia-ctk`)
- [`uv`](https://docs.astral.sh/uv/) (supplies Python 3.12 automatically) or Python 3.12+
- OpenSSH server (`openssh-server`) if connecting from another machine

### Linux compatibility

| Host | Status |
|---|---|
| Ubuntu 22.04 LTS, RTX 3090 24 GB, Docker 29, Driver 580 | Tested |
| Ubuntu 24.04, Debian 12, Fedora, Arch, openSUSE (rootful Docker + NVIDIA) | Expected to work |
| Rootless Docker, Podman, AMD ROCm | Planned |

---

## Step-by-Step Setup

### 1. Install `rigpod` on the Linux GPU machine

```bash
git clone https://github.com/adithyakanchan/rigpod.git
cd rigpod

# Install globally into ~/.local/bin/rigpod using Python 3.12 via uv
uv tool install --python 3.12 --editable .
```

Make sure `~/.local/bin` is on your `PATH` (or invoke `~/.local/bin/rigpod` directly):

```bash
export PATH="$HOME/.local/bin:$PATH"
rigpod --version
```

### 2. Verify host prerequisites with `rigpod doctor`

```bash
rigpod doctor
```

`rigpod doctor` checks Docker Engine, rootful mode, NVIDIA driver, NVIDIA Container Toolkit, CDI specs (`/var/run/cdi` or `/etc/cdi`), a real throwaway GPU container smoke test, disk space, SELinux, systemd user lingering, and the `rigpod` socket. It prints distro-specific fixes (`apt`, `dnf`, `pacman`, `zypper`) and **never runs `sudo`**.

### 3. Configure `rigpod` (optional)

Create `~/.config/rigpod/config.toml` on the GPU machine. All settings are optional; defaults work out of the box (`~/.local/share/rigpod` and `$XDG_RUNTIME_DIR/rigpod/rigpod.sock`).

```toml
# Store pod workspaces, shared volumes, encrypted master key, and SQLite DB on a large SSD
data_root = "/mnt/data/rigpod"

# SSH alias used to format copy-paste SSH tunnel / jump commands in `get-pod`
ssh_host = "gpu"

# Default bind address for published pod ports (keep 127.0.0.1 for local + SSH tunnel access)
port_bind_address = "127.0.0.1"

# Default /dev/shm size in MB (automatically capped at 50% of host RAM)
default_shm_mb = 8192

# Safety defaults
default_pids_limit = 4096
no_new_privileges = false
min_free_disk_gb = 5.0
reconcile_interval_seconds = 10.0

# Copy proxy settings from ~/.docker/config.json into pods and workers. Off by default because
# proxy URLs often contain a password that every container could then read.
# inject_docker_proxy = true

# Image for the short-lived helper that measures and deletes workspaces and volumes. The default
# is a specific Alpine build, pulled when first needed. rigpod never substitutes another image,
# so on an offline machine load this one yourself or name one you already have.
# helper_image = "alpine@sha256:..."

# Public key for pods with SSH enabled. Required if ~/.ssh holds several different keys.
# default_ssh_public_key = "ssh-ed25519 AAAA... you@laptop"

# Optional: owner-only extra host mounts (read-only by default; never modifiable via MCP tools)
# [[extra_mounts]]
# host_path = "/srv/datasets"
# container_path = "/datasets"
# read_only = true
```

### 4. Start the `rigpod` service

Run as a persistent systemd user service (recommended so it survives SSH disconnects and reboots):

```bash
rigpod install-service
systemctl --user daemon-reload
systemctl --user enable --now rigpod
systemctl --user status rigpod
```

To keep user services running after logout and start automatically at boot, enable lingering once on the GPU machine:

```bash
sudo loginctl enable-linger "$USER"
```

*(Where systemd is absent, run `rigpod serve` in the foreground or under your own process supervisor.)*

### 5. Set up passwordless SSH from your laptop/workstation (for remote agents)

Add a host alias in `~/.ssh/config` on your laptop/Mac (using mDNS `.local` avoids DHCP IP changes on a home LAN):

```sshconfig
Host gpu
    HostName <your-linux-host>.local
    User <your-linux-user>
    IdentityFile ~/.ssh/id_ed25519
```

If your key is not on the server yet, create one if needed and copy it over. Naming the key with `-i` avoids authorizing every key in your SSH agent:

```bash
ssh-keygen -t ed25519
ssh-copy-id -i ~/.ssh/id_ed25519.pub gpu
```

On Windows, or if the server has password login disabled, add the contents of `id_ed25519.pub` as a new line in `~/.ssh/authorized_keys` on the server yourself.

The first connection shows the server's key fingerprint. Before you accept it, check that it matches one printed on the server itself by `rigpod remote-setup`, or by `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. Then check that an agent can connect without being asked anything:

```bash
ssh gpu
ssh -o BatchMode=yes gpu '~/.local/bin/rigpod capacity'
```

If your key has a passphrase, load it into your SSH agent first (`ssh-add`).

### 6. Use your server from anywhere (optional, Tailscale)

The alias above only works on your local network. [Tailscale](https://tailscale.com) gives the server a private name that works from any network, with no router changes and nothing exposed to the public internet. Your SSH key still controls who can log in.

**On the server:**

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
rigpod remote-setup
```

`rigpod remote-setup` prints the exact steps for your laptop, with the server's name, your username, and the rigpod path filled in. It changes nothing.

**On the laptop:** [install Tailscale](https://tailscale.com/download), sign in with the same account, and follow the printed steps. If you already use rigpod over SSH, that means changing one line:

```sshconfig
Host gpu
    HostName my-server.example-tailnet.ts.net
```

Your agent configuration stays the same, and the alias keeps working at home.

**Good to know:**

- **Other services become reachable too.** Anything on the server listening on `0.0.0.0` can be reached by every device your Tailscale policy allows, and UFW rules may not block it. Restrict access in Tailscale before inviting anyone else.
- **Key expiry.** Tailscale signs servers out after a set period unless you [disable key expiry](https://tailscale.com/docs/features/access-control/key-expiry) for that machine. Do this only for a server you trust, not for laptops.
- **Tailscale SSH.** If it is on, agents can get stuck on a browser sign-in. `rigpod remote-setup` detects this and explains how to turn it off without locking yourself out.
- **SSH into pods.** rigpod uses the SSH key it finds on the server if there is only one. If there are several, pass `sshPublicKey` or set `default_ssh_public_key` to say which one may log in.
- **Using a different alias.** Set `ssh_host` in `config.toml` to match and restart rigpod. Running pods show the old connection commands until they are restarted.

**If step 4 of the printed instructions fails:**

| Symptom | Check |
|---|---|
| Name does not resolve | Tailscale is connected on the laptop and using Tailscale DNS, or use the printed IP address |
| Connection times out | Both devices are online in the [admin console](https://login.tailscale.com/admin/machines), your access policy allows port 22, and the server's firewall allows SSH on `tailscale0` |
| Connection refused | The SSH server is running and listening on all addresses; if it uses a custom port, add `Port` to the alias |
| `Permission denied` | Your key is in the server's `authorized_keys` and loaded on the laptop |
| `Host key verification failed` | Connect once with plain `ssh gpu` and compare the fingerprint with the one `rigpod remote-setup` prints on the server. If SSH warns that the key **changed**, find out why before accepting it |

To undo this, put the old `HostName` back.

---

## Connecting AI Agents (MCP)

`rigpod` never edits your agent configuration files automatically. Copy the snippet for your client below.

- **Remote agent (Mac/laptop → Linux GPU host over SSH)**: use `ssh -T gpu '~/.local/bin/rigpod' mcp` (replace `gpu` with your SSH host alias). Keep the quotes when typing it in a shell: without them, `~` expands to your laptop's home directory instead of the server's.
- **Local agent (running directly on the Linux GPU host)**: use `command: "rigpod"` (or `~/.local/bin/rigpod`) and `args: ["mcp"]`.

### Claude Code

```bash
claude mcp add --transport stdio rigpod -- ssh -T gpu '~/.local/bin/rigpod' mcp
```

Or add to `.mcp.json`:

```json
{
  "mcpServers": {
    "rigpod": {
      "command": "ssh",
      "args": ["-T", "gpu", "~/.local/bin/rigpod", "mcp"]
    }
  }
}
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.rigpod]
command = "ssh"
args = ["-T", "gpu", "~/.local/bin/rigpod", "mcp"]
```

### Gemini CLI (`~/.gemini/settings.json`)

```json
{
  "mcpServers": {
    "rigpod": {
      "command": "ssh",
      "args": ["-T", "gpu", "~/.local/bin/rigpod", "mcp"]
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
      "args": ["-T", "gpu", "~/.local/bin/rigpod", "mcp"]
    }
  }
}
```

### Installing the Agent Skill (`SKILL.md`)

The skill teaches your agent best practices: checking capacity, using `keepAlive`, `start-process` for long jobs, and fetching outputs before `delete-pod`.

Install it for Claude Code, Codex and Gemini CLI with the [`skills`](https://github.com/vercel-labs/skills) CLI (requires Node.js):

```bash
npx skills add adithyakanchan/rigpod -g -a claude-code codex gemini-cli
```

This saves one copy in `~/.agents/skills/rigpod`, which Codex and Gemini CLI read directly, and links it into `~/.claude/skills`. Use `-a '*'` for every supported agent. Update it after a new rigpod release with `npx skills update -g`, or remove it with `npx skills remove rigpod -g`.

To install by hand instead, copy [`skill/rigpod/SKILL.md`](skill/rigpod/SKILL.md) into your agent's skills directory:

| Client | Skill path |
|---|---|
| Claude Code | `~/.claude/skills/rigpod/SKILL.md` |
| Codex | `~/.codex/skills/rigpod/SKILL.md` |
| Gemini CLI / Antigravity | `~/.gemini/skills/rigpod/SKILL.md` |

Clients that don't load skills still receive concise workflow instructions automatically via the MCP server's `instructions` field.

---

## MCP Tool Reference (38 Tools)

| Category | Tools |
|---|---|
| **Host capacity** | `get-capacity` |
| **Pod lifecycle** | `create-pod`, `list-pods`, `get-pod`, `update-pod`, `start-pod`, `stop-pod`, `delete-pod` |
| **Short commands & logs** | `exec-pod`, `stream-pod-logs` |
| **Long-running GPU jobs** | `start-process`, `list-processes`, `get-process`, `stop-process` |
| **Templates** | `create-template`, `list-templates`, `get-template`, `delete-template` |
| **Shared volumes** | `create-volume`, `list-volumes`, `get-volume`, `delete-volume` |
| **Secrets** | `create-secret`, `list-secrets`, `delete-secret` |
| **Private registries** | `create-registry`, `list-registries`, `delete-registry` |
| **Local serverless** | `create-endpoint`, `list-endpoints`, `get-endpoint`, `update-endpoint`, `delete-endpoint`, `run-job`, `get-job`, `list-jobs`, `cancel-job`, `purge-endpoint-queue` |

### Local Serverless (`http` & `sdk` modes)

Define multiple GPU model endpoints on a single GPU machine (e.g. Whisper, Flux, vLLM, or serverless worker SDK containers) with `minWorkers: 0` and an `idleTimeoutSeconds`. When a job arrives, `rigpod` starts a worker container, runs the job, returns JSON output (or incremental stream chunks), and scales back to zero when idle to free VRAM. If a pod or competing endpoint needs the GPU while a worker is idle, `rigpod` preempts the idle worker immediately without waiting for the idle timeout.

- **`http` mode**: Wraps any HTTP server container (`--mode http --http-port 8000 --http-health-path /health --http-invoke-path /invoke`). Servers inside worker containers should bind to `0.0.0.0`.
- **`sdk` mode**: Runs unmodified pull-based serverless worker images over an isolated Docker bridge (`rigpod0`, ICC disabled) with per-worker tokens (stored as SHA-256 hashes), peer-IP checks, streaming chunks, progress updates, cancellation, and startup fitness-check handling. Attach a shared volume (`--volume hf-cache:/root/.cache/huggingface:rw`) so cold starts reuse cached model weights.

---

## CLI Quick Reference

```bash
# Diagnostics & host status
rigpod doctor
rigpod capacity
rigpod remote-setup                          # how to reach this server from anywhere (Tailscale)

# Shared volumes, secrets, registries, and templates
rigpod volumes create --name hf-cache --description "HuggingFace cache"
rigpod secrets set HF_TOKEN                  # prompts privately (or --value-stdin)
rigpod registries add --name ghcr --server ghcr.io --username myuser --password-stdin
rigpod templates create --name pytorch25 \
  --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
  --gpu-count 1 --keep-alive --jupyter --auto-stop-minutes 120

# Create a pod from a template with a shared volume and secret
rigpod pods create --name train-run \
  --template pytorch25 \
  --volume hf-cache:/data:rw \
  --secret HF_TOKEN \
  --queue-if-busy

# Or share a GPU explicitly across two pods
rigpod pods create --name eval-pod \
  --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
  --gpu-count 1 --gpu-shared --keep-alive

# Inspect, update, shell, and copy files
rigpod pods list
rigpod pods get <pod-id> --workspace-size
rigpod pods update <pod-id> --auto-stop-minutes 60
rigpod shell <pod-id>
rigpod jupyter <pod-id>                      # sign-in link for a pod created with --jupyter
rigpod cp <pod-id>:/workspace/model.pt ./model.pt

# Short commands (<= 25s) & long-running GPU jobs
rigpod exec <pod-id> -- nvidia-smi
rigpod ps start <pod-id> --name train -- python3 /workspace/train.py
rigpod ps list <pod-id>
rigpod ps get <pod-id> <process-id> --tail 100
rigpod ps stop <pod-id> <process-id>

# Stop (releases GPU, keeps container disk & /workspace) or delete
rigpod pods stop <pod-id>
rigpod pods start <pod-id>
rigpod pods delete <pod-id>

# Local serverless endpoints & jobs (scale-to-zero VRAM management)
rigpod endpoints create --name whisper --mode http \
  --image my-whisper-server:latest --gpu-count 1 \
  --http-port 8000 --http-health-path /health --http-invoke-path /transcribe \
  --min-workers 0 --max-workers 1 --idle-timeout 120 \
  --volume hf-cache:/root/.cache/huggingface:rw
rigpod endpoints list
rigpod jobs run whisper --input '{"audio_url": "https://..."}' --wait 30
rigpod jobs get whisper <job-id> --since-seq 0
rigpod jobs cancel whisper <job-id>
rigpod endpoints delete whisper
```

---

## Security Model

**Anyone who can use rigpod effectively has root on the GPU machine.** It controls Docker, and [Docker access is equivalent to root](https://docs.docker.com/engine/install/linux-postinstall/). Your OS and SSH logins are the security boundary. Treat the agents you connect, the images you run, and anyone who can write to your shared volumes as trusted. To report a vulnerability, see [SECURITY.md](SECURITY.md).

### Network

| Listener | Address | Who can reach it |
|---|---|---|
| Management API | Unix socket, mode `0600` in a `0700` directory | Only the account running rigpod |
| Worker callbacks (TCP) | Docker bridge gateway, `172.30.240.1:18787` by default | The host and its containers. Everything except a health check needs that worker's own token, sent from its own IP address |
| Published pod ports | `127.0.0.1` by default | Any local user, or you through an SSH tunnel |

- The callback listener starts only once an `sdk`-mode endpoint needs a worker. It never binds to `0.0.0.0` and has no management functions. It isn't published to your network, but a machine on the same LAN could route to it unless the host's firewall blocks that.
- Serverless workers run on a separate bridge where containers can't reach each other. rigpod refuses to use an existing Docker network with that name unless its settings match.
- **Pods share Docker's default bridge, so they can usually reach each other's ports directly**, even ports published only on `127.0.0.1`. Use authentication for services inside pods.
- On Docker Engine versions before 28, other machines on the same local network could reach ports published on `127.0.0.1` in [some configurations](https://docs.docker.com/engine/network/port-publishing/). Use Engine 28 or newer.

### Containers and files

- **No privileged containers**: pods run with `privileged=False` and no host namespaces or Docker socket. Requests can't add devices, capabilities, sysctls, or security options. CPU pods (`gpuCount=0`) always receive `NVIDIA_VISIBLE_DEVICES=void`.
- **Workspace and volume cleanup**: files are measured and deleted in a short-lived container that has no network and mounts only that directory, so symlinks can't lead onto the host. Its image is pinned by digest.
- **Job files stay in the container**: logs, PIDs, and exit codes are read through `docker exec`, never by opening host paths.
- **Several rigpod instances can share a Docker daemon**: each one only stops or removes its own containers. Ownership follows the `data_root` path, so **delete your pods and endpoints before moving it**.
- **Not a multi-tenant sandbox**: containers share the host's Linux kernel. Don't run hostile code.

### Credentials

- **Encrypted at rest**: secrets, registry passwords, environment values, and Jupyter tokens are encrypted with the key in `<data_root>/.master.key`. Responses show environment values as `***REDACTED***`.
- **Not encrypted**: job inputs, outputs, and stream chunks, plus anything your workloads write to disk or logs. Don't put credentials in job inputs.
- **Entering secrets**: run `rigpod secrets set NAME` and type the value at the prompt. A value passed as an argument stays in your shell history, and one given to an agent stays in its transcript.
- **Jupyter**: `rigpod jupyter <pod>` prints the sign-in link. The token changes each time the pod starts and never appears in `list-pods` or `get-pod`.
- **Backups**: store `.master.key` separately from the database, because the two together reveal everything. Without the key you can still list, stop, and delete pods, but not start anything that uses stored credentials.

### Which secrets a container receives

`secretNames` (`--secret` on the command line) follows the same rules for pods and serverless endpoints:

| You pass | The container receives |
|---|---|
| Nothing | The secrets of its template, or on an update the ones it already has |
| A list | Exactly that list |
| `[]` or `--no-secrets` | None |
| Nothing, but with a different `image` than the template or current container | Nothing is created or changed. rigpod stops and asks which secrets the new image may have |

Plain `env` values work differently. A template's values are always passed on, **even to a different image**, and any you set are added on top. Keep credentials in secrets, not in a template's `env`.

## Development & Testing

```bash
uv sync --locked --python 3.12 --extra dev
uv run ruff check src tests scripts
uv run pytest -v -m "not docker"
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before running the Docker tests or a development version next to a rigpod you rely on.

## License

Apache-2.0. See [LICENSE](LICENSE).
