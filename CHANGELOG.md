# Changelog

All notable changes to `rigpod` will be documented in this file.

## [0.1.0] - 2026-12-16

### Added
- **Control-plane service (`rigpod serve`)**: FastAPI ASGI server over a private `0600` Unix domain socket in a `0700` directory, SQLite WAL state store, Docker event listener, and periodic reconciler.
- **GPU & Docker management**: NVML discovery, CDI (`nvidia.com/gpu=<UUID>`) preferred with legacy NVIDIA runtime fallback, exclusive and opt-in shared GPU scheduling, FIFO GPU queue, CPU pod isolation (`NVIDIA_VISIBLE_DEVICES=void`), post-start GPU health probe, 8 GB default `/dev/shm` capped at 50% host RAM, and helper-container workspace cleanup.
- **Pod lifecycle & long-running jobs**: async image pulls with progress, idempotent `requestKey`, timed auto-stop (`autoStopAfterMinutes`), live and recreate `update-pod`, optional SSH (`enableSsh`) and Jupyter (`enableJupyter`) access, bounded `exec-pod` (<= 25s with process-group timeout kill), and restart-surviving detached processes (`start-process`, `list-processes`, `get-process`, `stop-process`) with `/proc/<pid>/stat` start-time verification.
- **Reusable resources**: saved pod templates, persistent shared volumes (SELinux `:z` aware), Fernet-encrypted secrets, and Fernet-encrypted private container registry credentials.
- **MCP server, CLI, `doctor`, & Skill**: 28 MCP stdio tools with `ToolAnnotations` and instructions, full Click CLI (`serve`, `mcp`, `doctor`, `install-service`, `capacity`, `pods`, `exec`, `logs`, `ps`, `shell`, `cp`, `templates`, `volumes`, `secrets`, `registries`), and `skill/rigpod/SKILL.md`.
- **CI & release**: GitHub Actions lint, Python 3.12/3.13 unit tests, real Docker Engine CPU integration tests, wheel build verification, and PyPI Trusted Publishing release workflow.
