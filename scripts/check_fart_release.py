"""Read-only integrity check of the FART model, its companions and mounted runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "data/plains/conus"
OVERRIDE = Path("/etc/systemd/system/weather-plains.service.d/preview.conf")
PRIORITY = OVERRIDE.with_name("zz-model-priority.conf")
CGROUP = Path("/sys/fs/cgroup/system.slice")
LOG = logging.getLogger(__name__)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if path.is_symlink() or digest(path) != expected:
        raise ValueError(f"Incorrect release file {path}")


def settings(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        if line.startswith("Environment="):
            for entry in shlex.split(line.removeprefix("Environment=")):
                key, value = entry.split("=", 1)
                if key.startswith("WX_PLAINS_"):
                    env[key] = value
    return env


def verify_echo_sources(snapshot: Path, files: set[Path], report: dict) -> None:
    """Check the cloud model's training-time source pins before switching the publisher."""
    dependencies = report["selection"]["dependencies"]
    if not isinstance(dependencies, dict) or not dependencies:
        raise ValueError("Missing continental echo source pins")
    for module, checksum in dependencies.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", module):
            raise ValueError("Invalid continental echo module")
        path = Path("plains") / f"{module}.py"
        if path not in files:
            raise ValueError(f"Continental echo dependency omitted from inventory {path}")
        verify(snapshot / path, checksum)


def verify_bundle(
    name: str, checksum: str, parent: str | None, kind: str | None, snapshot: Path, files: set[Path]
) -> None:
    if not re.fullmatch(r"fart-[a-z0-9-]+", name):
        raise ValueError("Invalid package name")
    folder = HOME / "releases" / name
    path = folder / "manifest.json"
    verify(path, checksum)
    info = json.loads(path.read_bytes())
    if not info["files"] or info["version"] != name:
        raise ValueError(f"Bad identity {name}")
    for key, sha in info["files"].items():
        if key != Path(key).name:
            raise ValueError("Unexpected nested payload")
        verify(folder / key, sha)
    if parent is not None:
        report = json.loads((folder / "verification.json").read_bytes())
        if (
            info["parent"] != parent or info["kind"] != kind
            or "verification.json" not in info["files"]
            or report["approved"] is not True
            or not 0 < report["last_valid"] < int(time.time() // 3600)
        ):
            raise ValueError(f"Invalid parent or verification for {name}")
        if kind == "background":
            verify_echo_sources(snapshot, files, report)
    else:
        if info["preview"] or info["horizon"] != 60 or info["projection"] is None:
            raise ValueError("Unexpected base configuration")
        for filename, sha in info["geography"].items():
            verify(HOME / filename, sha)
    LOG.info("%s %s", name, checksum)


def check_resource_limits(actual: dict[str, str], groups: Path = CGROUP) -> None:
    """Verify both the declared limits and the effective scheduling weights."""
    required = {
        "DropInPaths": f"{OVERRIDE} {PRIORITY}",
        "MemoryHigh": str(14 << 30),
        "MemoryMax": str(15 << 30),
        "MemorySwapMax": "0",
        "CPUQuotaPerSecUSec": "3.500000s",
        "CPUWeight": "200",
        "IOWeight": "100",
        "Nice": "0",
    }
    if any(actual.get(k) != v for k, v in required.items()):
        raise ValueError(f"Unexpected service overrides or resource limits {actual}")
    for name in ("weather-plains.service", "weather-pipeline.service"):
        unit = groups / name
        cpu = (unit / "cpu.weight").read_text().strip()
        io = (unit / "io.weight").read_text().strip()
        if cpu != required["CPUWeight"] or io != "default " + required["IOWeight"]:
            raise ValueError(f"Different effective model scheduling weights in {name}")


def check(snapshot: str | None, pin: str | None) -> None:
    mounted = None
    if snapshot is None:
        text = OVERRIDE.read_text()
        matches = set(re.findall(r"/conus/promotion/([a-zA-Z0-9_-]+)/", text))
        if len(matches) != 1:
            raise ValueError("Expected a single production snapshot")
        snapshot = matches.pop()
        properties = subprocess.check_output([
            "systemctl", "show", "weather-plains.service", "-p",
            "MainPID,DropInPaths,MemoryHigh,MemoryMax,MemorySwapMax,CPUWeight,CPUQuotaPerSecUSec,IOWeight,Nice"
        ], text=True)
        actual = dict(line.split("=", 1) for line in properties.splitlines())
        check_resource_limits(actual)
        verify(PRIORITY, digest(ROOT / "systemd" / PRIORITY.parent.name / PRIORITY.name))
        LOG.info("Effective service settings %s", actual)
        pid = int(actual["MainPID"])
        if pid <= 0:
            raise ValueError("Publisher is down")
        proc = Path("/proc") / str(pid)
        mounted = proc / "root" / ROOT.relative_to("/") / "pipeline"
        running = dict(item.split("=", 1) for item in (proc / "environ").read_text().split("\0")
                       if item.startswith("WX_PLAINS_"))
    if not re.fullmatch(r"r[0-9]+[a-z0-9_-]*", snapshot):
        raise ValueError("Invalid snapshot")
    snap = HOME / "promotion" / snapshot
    conf = snap / "preview.conf"
    env = settings(conf)
    sha = digest(snap / "snapshot.sha256")
    if pin and pin != sha:
        raise ValueError(f"Unexpected {snapshot} manifest digest")
    if mounted:
        verify(OVERRIDE, digest(conf))
        if any(running.get(k) != v for k, v in env.items()):
            raise ValueError("The supervisor environment differs from the override")
        if any(k.endswith(("_VERSION", "_SHA256")) and k not in env for k in running):
            raise ValueError("Unexpected release configuration")
    files = set()
    for row in (snap / "snapshot.sha256").read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path in files:
            raise ValueError("Invalid snapshot inventory")
        files.add(path)
        verify(snap / path, expected)
        if mounted and path not in (Path("weather-plains.service"), Path("preview.conf")):
            verify(mounted / path, expected)
    required = {Path(f) for f in ("preview.conf", "plains/publish.py", "plains/conditions.py", "plains/companions.py")}
    if not required <= files:
        raise ValueError("Missing key files in snapshot inventory")
    base = (ROOT / "data/plains/active").resolve(strict=True)
    if base.parent != HOME / "releases" or base.name != env["WX_PLAINS_DAILY_VERSION"]:
        raise ValueError("Unexpected active base")
    geometry = HOME / "extended/geometry.json"
    verify(geometry, env["WX_PLAINS_GEOMETRY_SHA256"])
    for filename, checksum in json.loads(geometry.read_bytes())["files"].items():
        if Path(filename).name != filename:
            raise ValueError("Unexpected geometry filename")
        verify(geometry.parent / filename, checksum)
    parent = digest(base / "manifest.json")
    verify_bundle(base.name, parent, None, None, snap, files)
    versions = {k.removesuffix("_VERSION") for k in env if k.endswith("_VERSION") and k != "WX_PLAINS_DAILY_VERSION"}
    pins = {k.removesuffix("_SHA256") for k in env if k.endswith("_SHA256") and k != "WX_PLAINS_GEOMETRY_SHA256"}
    if not versions or versions != pins:
        raise ValueError("Package names and checksums are inconsistent")
    for prefix in sorted(versions):
        verify_bundle(env[prefix + "_VERSION"], env[prefix + "_SHA256"], parent,
                      prefix.removeprefix("WX_PLAINS_").lower(), snap, files)
    LOG.info("Verified %s %s (%d files, %d companions) SHA256 %s",
             "mounted" if mounted else "staged", snapshot, len(files), len(versions), sha)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", help="Check a staged snapshot without requiring a running service")
    parser.add_argument("--pin", help="Expected SHA256 of snapshot.sha256")
    args = parser.parse_args()
    check(args.staged, args.pin)
