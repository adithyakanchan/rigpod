# Contributing to rigpod

Contributions are welcome!

## Local setup

```bash
git clone https://github.com/adithyakanchan/rigpod.git
cd rigpod
uv sync --locked --python 3.12 --extra dev
```

**If you also use rigpod on this machine**, keep this checkout separate from the one your service runs from. `uv tool install --editable` runs whatever is in its checkout, so switching that one to a contributor's branch runs their code with Docker access on the next restart.

To try a development version, give it its own state so it doesn't touch your real pods:

```bash
export RIGPOD_CONFIG=/tmp/rigpod-dev/config.toml
export RIGPOD_DATA_ROOT=/tmp/rigpod-dev/data
export RIGPOD_SOCKET_PATH=/tmp/rigpod-dev/run/rigpod.sock
uv run rigpod serve
```

To run serverless endpoints in both at once, also change `serverless_network_name`, `serverless_bridge_name`, `serverless_subnet`, `serverless_gateway`, and `serverless_callback_port` in the development config.

## Running checks

```bash
# Lint
uv run ruff check src tests scripts

# Fast unit & failure tests (no Docker or GPU needed)
uv run pytest -v -m "not docker"

# Real Docker Engine CPU integration tests
RIGPOD_DOCKER_TESTS=1 uv run pytest -v -m docker
```

The Docker tests create and remove real containers and networks. Run them in a VM or on a machine where nothing else uses Docker, or let CI run them. Review a pull request's code before running it locally: tests with Docker access can do anything to your machine.

## Packaging

Release archives contain only what `pyproject.toml` lists. If you add a file that should ship, add it there, commit it, and check the result:

```bash
uv build --build-constraints build-constraints.txt --require-hashes
python3 scripts/check_dist.py
```

## Security issues

Please don't open a public issue. See [SECURITY.md](SECURITY.md).

## Reporting distro & GPU test results

If you test `rigpod doctor` and a real GPU pod on a Linux distribution other than Ubuntu 22.04 (for example Ubuntu 24.04, Debian 12, Fedora, Arch, or openSUSE), please open an issue or PR updating the compatibility table in `README.md` with your distro, kernel, Docker version, NVIDIA driver version, and whether CDI worked.
