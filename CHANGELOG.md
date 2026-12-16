# Changelog

All notable changes to `rigpod` will be documented in this file.

## [0.3.0] - 2026-12-16

### Added
- **`rigpod remote-setup`**: prints the laptop steps for using the server from anywhere over Tailscale, with the server name, username, and rigpod path filled in. It also points out Tailscale key expiry and Tailscale SSH. Read-only, no new dependencies.
- README guide for using your server from anywhere, plus first-time SSH key setup and troubleshooting.

### Fixed
- README: quoted `~/.local/bin/rigpod` in the Claude Code command, which expanded to the laptop's home directory instead of the server's.

## [0.2.1] - 2026-12-16

### Fixed
- **Orphan container sweep (instance-scoped)**: reconcilers now tag containers with a stable per-`data_root` `rigpod.instance_id` label and remove orphaned `rigpod.pod_id` and `rigpod.worker_id` Docker containers belonging to the same instance, while safely ignoring containers from other `rigpod` instances sharing the Docker daemon.
- **Preemption-to-reservation race**: serialized idle-worker GPU preemption and GPU reservation across pod creation, pod start, and worker spawning with a shared `asyncio.Lock`.
- **Bridge recreation recovery**: `ensure_serverless_network()` now reports when the `rigpod0` bridge network was recreated (e.g., after `docker network prune`), prompting `ServerlessManager` to cleanly rebind `WorkerCallbackServer` and re-run the bridge reachability probe before spawning workers.

### Added
- Real worker SDK subprocess contract test (`tests/test_sdk_contract.py`) covering sync execution with progress updates, async generator streaming, `refresh_worker` drain/recycle, and async job cancellation against `WorkerCallbackServer` on loopback in CI.

## [0.2.0] - 2026-12-16

### Added
- **Local Serverless GPU Endpoints (Step 4)**:
  - Unified GPU reservation schema (`gpu_reservations` with `owner_type` + `owner_id`, `PRAGMA user_version` + automatic pre-migration DB backup) and unified FIFO scheduling with anti-starvation and transactional idle-worker GPU preemption (`reclaimableGpuCount` in `get-capacity`).
  - Dedicated `WorkerContainerSpec` preserving unmodified image `WORKDIR`/`CMD`/`ENTRYPOINT` with `no_new_privileges=True` by default and no implicit `/workspace` shadowing.
  - **`http` worker mode**: health polling, strict non-redirect/no-proxy dispatch, streaming payload byte caps, and worker recycle on cancel/timeout.
  - **`sdk` worker mode**: isolated Docker bridge (`rigpod0`, `enable_icc=false`) and dedicated callback ASGI server with SHA-256 per-worker tokens, peer-IP enforcement, attempt-scoped callbacks (`attempt_id` → `job_id`), `429` draining backoff, persistent `job-stop` redelivery + 15s grace recycle, byte-capped streaming chunks, startup fitness-check handling, crash-loop backoff (`UNHEALTHY` after 3 crashes), and deterministic recycle-on-restart.
  - 10 new MCP tools (`create-endpoint`, `list-endpoints`, `get-endpoint`, `update-endpoint`, `delete-endpoint`, `run-job`, `get-job`, `list-jobs`, `cancel-job`, `purge-endpoint-queue` — 38 tools total), matching REST API endpoints, and `rigpod endpoints` / `rigpod jobs` CLI groups.

### Fixed
- Prevented queued stopped pod containers from being promoted onto a different physical GPU UUID without explicit recreation.
- Serialized reconciler runs with an `asyncio.Lock` and ensured partial containers are removed if `docker.start()` fails.
- Enforced registry host matching for explicit `registryId` and endpoint reference protection in `delete-volume`, `delete-secret`, and `delete-registry`.

## [0.1.0] - 2026-12-16

### Added
- **Control-plane service (`rigpod serve`)**: FastAPI ASGI server over a private `0600` Unix domain socket in a `0700` directory, SQLite WAL state store, Docker event listener, and periodic reconciler.
- **GPU & Docker management**: NVML discovery, CDI (`nvidia.com/gpu=<UUID>`) preferred with legacy NVIDIA runtime fallback, exclusive and opt-in shared GPU scheduling, FIFO GPU queue, CPU pod isolation (`NVIDIA_VISIBLE_DEVICES=void`), post-start GPU health probe, 8 GB default `/dev/shm` capped at 50% host RAM, and helper-container workspace cleanup.
- **Pod lifecycle & long-running jobs**: async image pulls with progress, idempotent `requestKey`, timed auto-stop (`autoStopAfterMinutes`), live and recreate `update-pod`, optional SSH (`enableSsh`) and Jupyter (`enableJupyter`) access, bounded `exec-pod` (<= 25s with process-group timeout kill), and restart-surviving detached processes (`start-process`, `list-processes`, `get-process`, `stop-process`) with `/proc/<pid>/stat` start-time verification.
- **Reusable resources**: saved pod templates, persistent shared volumes (SELinux `:z` aware), Fernet-encrypted secrets, and Fernet-encrypted private container registry credentials.
- **MCP server, CLI, `doctor`, & Skill**: 28 MCP stdio tools with `ToolAnnotations` and instructions, full Click CLI (`serve`, `mcp`, `doctor`, `install-service`, `capacity`, `pods`, `exec`, `logs`, `ps`, `shell`, `cp`, `templates`, `volumes`, `secrets`, `registries`), and `skill/rigpod/SKILL.md`.
- **CI & release**: GitHub Actions lint, Python 3.12/3.13 unit tests, real Docker Engine CPU integration tests, wheel build verification, and PyPI Trusted Publishing release workflow.
