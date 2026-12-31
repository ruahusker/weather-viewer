"""Mirror public run facts to a small static document. Never run SSH per page view."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time

DATA = Path("data")
OUTPUT = DATA / "verification" / "fart-live.json"
RELEASE = Path("/etc/systemd/system/weather-plains.service.d/preview.conf")
SAMPLER = Path(__file__).with_name("fart_host.py")
TARGETS = {"Vibe": "", "M1": "plains-ai", "M5": "plains-m5"}


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return {}


def learning(p: dict) -> dict:
    """Extract the current issued run's calibration tests, separate from peer scoring."""
    info = p.get("learning") or {}
    bands = []
    for row in info.get("evaluations", []):
        fields = {}
        for name, before, after, n in zip(row["fields"], row["before"], row["after"], row["pairs"]):
            if name in ("temperature", "dew_point", "speed", "peak", "pressure", "wet_hour",
                        "low_ceiling", "low_visibility", "wind_30") and n > 0:
                fields[name] = [before, after, n, name in row["accepted"]]
        bands.append(dict(leads=row["leads"], fields=fields))
    return dict(issues=info.get("issues"), through=info.get("train_through"), bands=bands)


@lru_cache(10)
def run(path: Path, modified: int) -> dict:
    meta = read(path)
    if not meta:
        return {}
    p = meta["plains"]
    obs, core = p["observations"], p.get("core_ensemble") or {}
    sources = {k: obs.get(k) for k in ("surface", "balloons", "radars", "gauges", "doppler_sites")}
    sources.update(cwop=(obs.get("cwop") or {}).get("accepted"), buoys=core.get("buoys_live"),
                   arctic=(core.get("arctic") or {}).get("surface_live"))
    return dict(stamp=path.parent.name, complete=meta["is_complete"], published=meta.get("published_at"),
                start=meta.get("started_at"), ready=meta["completed_fxx"], layers=len(meta["parameters"]),
                spacing=p.get("spacing_m"), cells=p.get("cells"), members=core.get("members"),
                air=(p.get("air_v2") or {}).get("members"), sources=sources, learning=learning(p))


def rendering(root: Path, staging: Path, ready: set, started: float) -> list:
    """Count new image files by lead, even when workers finish out of order."""
    frames = {}
    for layer in root.glob("build-*/maps/*"):
        if not re.fullmatch("[a-z0-9_]+", layer.name):
            continue
        try:
            for image in os.scandir(layer):
                match = re.fullmatch(r"f(\d{2,3})\.(?:png|webp)", image.name)
                if not match or (lead := int(match[1])) in ready:
                    continue
                stamp = image.stat().st_mtime
                if stamp < started:
                    continue
                row = frames.setdefault(lead, dict(lead=lead, count=0, last=0, written=False))
                row["count"] += 1
                if stamp > row["last"]:
                    row.update(last=stamp, layer=layer.name)
        except OSError:
            continue  # atomic switch or cleanup while reading
    for receipt in staging.glob("build-*/frame-*.json"):
        try:
            lead = int(receipt.stem[6:])
            if lead in frames and receipt.stat().st_mtime >= started:
                frames[lead]["written"] = True
        except (ValueError, OSError):
            continue
    return [frames[k] for k in sorted(frames)]


def snapshot(data: Path, now: int) -> dict:
    base, root = data / "plains", data / "rendered/plains"
    pub, progress = read(base / "publisher.json"), read(base / "progress.json")
    stamp, state = pub.get("stamp"), pub.get("state", "unknown")
    start = pub.get("started", 0)
    if progress.get("stamp") != stamp or progress.get("updated", 0) < start:
        progress = {}
    if state == "running" and now - pub.get("updated", 0) > 100:
        state = "stale"
    phase = progress.get("phase")
    if phase not in ("observations", "forecast", "render", "check"):
        phase = "starting"
    recent, ready, work = [], [], []
    for path in sorted(root.glob("2?????????/run_meta.json"), reverse=True)[:6]:
        try:
            item = run(path, path.stat().st_mtime_ns)
        except (OSError, KeyError, TypeError):
            continue
        if item:
            recent.append({k: v for k, v in item.items() if not recent or k != "learning"})
            if item["stamp"] == stamp:
                ready = item["ready"]
    if state == "running" and phase in ("forecast", "render"):
        work = rendering(root / ".staging", base / "staging", set(ready), start)
        if work:
            phase = "render"
    try:
        release = re.search(r"/promotion/(r\d+[a-z]*)/plains\b", RELEASE.read_text())
    except OSError:
        release = None
    return dict(time=now, stamp=stamp, state=state, phase=phase, started=start, finished=pub.get("finished"),
                heartbeat=pub.get("updated"), horizon=pub.get("horizon"), ready=ready, work=work,
                recent=recent, release=release and release[1])


def host(name: str) -> dict:
    folder = TARGETS[name]
    if folder:
        dest = os.getenv("FART_" + name)
        if not dest:
            return {"state": "unconfigured"}
        cmd = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=5",
               dest, f"cd ~/{folder} && .venv/bin/python -B -"]
    else:
        cmd = [sys.executable, "-B", "-"]
    output = subprocess.check_output(cmd, input=SAMPLER.read_bytes(), timeout=14, stderr=subprocess.DEVNULL)
    return json.loads(output)


def main() -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    hosts = read(OUTPUT).get("hosts", {})
    jobs, next_poll = {}, 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            now = int(time.time())
            if now >= next_poll and not jobs:
                jobs = {name: pool.submit(host, name) for name in TARGETS}
                next_poll = now + 75
            for name, job in list(jobs.items()):
                if job.done():
                    try:
                        hosts[name] = job.result()
                    except (ValueError, OSError, subprocess.SubprocessError):
                        hosts[name] = dict(hosts.get(name, {}), state="unreachable")
                    del jobs[name]
            try:
                doc = dict(snapshot(DATA, now), hosts=hosts)
                tmp = OUTPUT.with_suffix(".tmp")
                tmp.write_text(json.dumps(doc, allow_nan=False))
                tmp.replace(OUTPUT)
            except Exception:
                logging.exception("Could not update the public telemetry file")
            time.sleep(5)


if __name__ == "__main__":
    main()
