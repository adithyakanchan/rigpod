# Contributing to rigpod

Contributions are welcome!

## Local setup

```bash
git clone https://github.com/adithyakanchan/rigpod.git
cd rigpod
uv sync --python 3.12 --extra dev
```

## Running checks

```bash
# Lint
uv run ruff check src tests

# Fast unit & failure tests (no Docker or GPU needed)
uv run pytest -v -m "not docker"

# Real Docker Engine CPU integration tests (requires local Docker daemon)
RIGPOD_DOCKER_TESTS=1 uv run pytest -v -m docker
```

## Reporting distro & GPU test results

If you test `rigpod doctor` and a real GPU pod on a Linux distribution other than Ubuntu 22.04 (for example Ubuntu 24.04, Debian 12, Fedora, Arch, or openSUSE), please open an issue or PR updating the compatibility table in `README.md` with your distro, kernel, Docker version, NVIDIA driver version, and whether CDI worked.
