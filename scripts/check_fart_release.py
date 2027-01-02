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


def memory_profile(text: str) -> tuple[int, int]:
    """Accept only the two tested profiles, including during rollback."""
    values = tuple(
        re.findall(rf"^{key}=(.*)$", text, re.MULTILINE)
        for key in ("MemoryHigh", "MemoryMax")
    )
    for high, limit in ((14, 15), (16, 17)):
        if values == ([f"{high}G"], [f"{limit}G"]):
            return high, limit
    raise ValueError("Unknown or duplicate FART memory profile")


def check_resource_limits(
    actual: dict[str, str], groups: Path = CGROUP, *, memory: tuple[int, int] = (14, 15)
) -> None:
    """Verify both the declared limits and the effective scheduling weights."""
    required = {
        "DropInPaths": f"{OVERRIDE} {PRIORITY}",
        "MemoryHigh": str(memory[0] << 30),
        "MemoryMax": str(memory[1] << 30),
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


def verify_pacific(snap: Path, files: set[Path], env: dict[str, str]) -> None:
    """Verify regional pins without importing the model or opening its weights."""
    folder = Path("plains/r38")
    manifest = folder / "release.json"
    assets = {name for name in files if name.is_relative_to(folder)}
    pin = env.get("WX_PLAINS_PACIFIC_R38")
    if pin is None and not assets:
        return
    if not pin or manifest not in assets or env.get("WX_PLAINS_PACIFIC_R37") != "1":
        raise ValueError("Incomplete Pacific activation")
    verify(snap / manifest, pin)
    spec = json.loads((snap / manifest).read_bytes())
    if spec.get("version") != "r38-pacific-1":
        raise ValueError("Unsupported Pacific bundle")
    payload = spec["files"]
    expected = {"cloud.pt", "motion.pt", "spectral.pt", "steer.pt", "decoder.pt", "settings.json"}
    if spec.get("lifecycle"):
        expected.add("lifecycle.pt")
    if spec.get("graph"):
        expected.add("graph.pt")
    if "survival" in spec:
        extra = spec["survival"]
        point = extra.get("point", [])
        if (
            extra.get("version") != "pacific-survival-1"
            or extra.get("features") != "pacific-confidence-1"
            or not re.fullmatch(r"[0-9a-f]{64}", extra.get("freeze", ""))
            or not spec.get("innovation")
            or spec.get("lifecycle") != "seedChange"
            or len(point) != 4
            or not all(
                type(x) in (int, float) and lo <= x <= hi
                for x, (lo, hi) in zip(point, ((-4, 2), (0, 8), (0, 5), (0, 8)))
            )
        ):
            raise ValueError("Wrong Pacific survival configuration")
        expected.update({"survival.pt", "lifetime.pt"})
    if not expected <= payload.keys() or assets != {manifest, *(folder / n for n in payload)}:
        raise ValueError("Wrong Pacific inventory")
    for name, sha in payload.items():
        if name not in expected | {"lifetime.pt"}:
            raise ValueError("Unknown Pacific payload")
        verify(snap / folder / name, sha)
    config = json.loads((snap / folder / "settings.json").read_bytes())
    if ("lifetime" in config) != ("lifetime.pt" in payload):
        raise ValueError("Inconsistent Pacific head inventory")
    LOG.info("Verified Pacific reflectivity %s %s", spec["candidate"], pin)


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
        check_resource_limits(actual, memory=memory_profile(text))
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
    memory_profile(conf.read_text())
    env = settings(conf)
    sha = digest(snap / "snapshot.sha256")
    if pin and pin != sha:
        raise ValueError(f"Unexpected {snapshot} manifest digest")
    if mounted:
        verify(OVERRIDE, digest(conf))
        if any(running.get(k) != v for k, v in env.items()):
            raise ValueError("The supervisor environment differs from the override")
        if any((k.endswith(("_VERSION", "_SHA256")) or k == "WX_PLAINS_PACIFIC_R38")
               and k not in env for k in running):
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
    verify_pacific(snap, files, env)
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
