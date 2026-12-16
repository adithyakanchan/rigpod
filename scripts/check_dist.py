"""Check that built archives in dist/ contain only files tracked by Git.

Usage: python scripts/check_dist.py [dist-directory]
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def unexpected_files(names: set[str], tracked: set[str], generated: set[str]) -> list[str]:
    return sorted(names - tracked - generated)


def main(dist: Path) -> int:
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    tracked = set(listing.stdout.split("\0")) - {""}
    package = {
        name.removeprefix("src/")
        for name in tracked
        if name.startswith("src/rigpod/") and name.endswith(".py")
    }
    sdists, wheels = sorted(dist.glob("*.tar.gz")), sorted(dist.glob("*.whl"))
    if len(sdists) != 1 or len(wheels) != 1:
        print(f"Expected one sdist and one wheel in {dist}, found {len(sdists)} and {len(wheels)}")
        return 1

    problems: list[str] = []

    with tarfile.open(sdists[0]) as archive:
        members = archive.getmembers()
    problems += [f"sdist has a non-regular file: {m.name}" for m in members if not m.isreg()]
    # Every path is inside one top-level "rigpod-<version>/" directory.
    names = {m.name.partition("/")[2] for m in members}
    problems += [
        f"sdist has an untracked file: {name}"
        for name in unexpected_files(names, tracked, {"PKG-INFO"})
    ]
    problems += [f"sdist is missing: src/{name}" for name in sorted(package) if f"src/{name}" not in names]

    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
    info = "-".join(wheels[0].name.split("-")[:2]) + ".dist-info"
    generated = {
        f"{info}/{name}"
        for name in ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "licenses/LICENSE")
    }
    problems += [
        f"wheel has an unexpected file: {name}"
        for name in unexpected_files(names, package, generated)
    ]
    problems += [f"wheel is missing: {name}" for name in sorted(package - names)]

    print("\n".join(problems) or f"OK: {sdists[0].name} and {wheels[0].name}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist"))
