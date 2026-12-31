"""Passive training sampler. Also executed over SSH from stdin on the Macs."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time


ROOT = Path("data/plains/conus")
STEP = re.compile(r"\b(?:m(\d+)(?:\[([A-Z])\])? +)?(?:step[ =]+|cyc=)?(\d+)/(\d+)\b")
METRIC = re.compile(r"\b(ema|loss|raw|cov)=([0-9.]+)")
NAMES = {"v9_plains_arctic_na4nest": "V9 · Arctic + North America nest",
         "wave3_long120": "Wave 3 · Extended range", "wave3_nest": "Wave 3 · Nested grid",
         "build_6h": "ATMS temperature archive", "atms_v2": "ATMS archive",
         "gusts_na3": "North America gusts"}


def read_log(path: Path) -> dict:
    """Only release categorical labels and numeric statistics, never log text."""
    name = next((v for k, v in NAMES.items() if path.stem.startswith(k)), "FART training")
    with path.open("rb") as f:
        head = f.read(4096).decode(errors="replace")
        f.seek(max(0, os.fstat(f.fileno()).st_size - 131072))
        lines = f.read().decode(errors="replace").splitlines()
    device = re.search(r"training device (mps|cpu|cuda)\b", head, re.I)
    result = dict(job=name, logged=int(path.stat().st_mtime))
    if device:
        result["device"] = device[1].upper()
    history = []
    completed = set()
    previous = None
    for line in lines:
        match = STEP.search(line)
        if not match or not (match[1] or any(k in line for k in ("cyc=", "step ", "step=", "knots "))):
            continue
        member, stage, step, total = match.groups()
        step, total = int(step), int(total)
        if not 0 <= step <= total or total == 0:
            continue
        year = re.search(r"\b(20\d\d) day=", line)
        group = (member, stage, total, year and year[1])
        if group != previous or step < result.get("step", 0):
            history.clear()
            result.pop("metric", None)
        previous = group
        if member and step == total:
            completed.add(member)
        result.update(step=step, total=total, member=member, stage=stage, year=group[-1])
        values = {k: float(v) for k, v in METRIC.findall(line) if re.fullmatch(r"\d+(\.\d+)?", v)}
        for key in ("ema", "loss", "raw", "cov"):
            if key in values and math.isfinite(values[key]):
                result["metric"] = key
                history.append([step, values[key]])
                break
    result["history"] = history[-40:]
    result["completed"] = len(completed)
    return result


def stdout_path(pid: str) -> Path | None:
    """Only read regular logs beneath this project's CONUS directory."""
    if Path("/proc").is_dir():
        path = Path(f"/proc/{pid}/fd/1").resolve()
    else:
        text = subprocess.run(["/usr/sbin/lsof", "-a", "-p", pid, "-d", "1", "-Fn"],
                              capture_output=True, text=True, timeout=4).stdout
        path = Path(next((s[1:] for s in text.splitlines() if s.startswith("n/")), ".")).resolve()
    if path.is_relative_to(ROOT.resolve()) and path.suffix == ".log" and path.is_file():
        return path
    return None


def sample() -> dict:
    """Report the main trainer or archive builder plus resource use for that process."""
    output = subprocess.check_output(["ps", "-axww", "-o", "pid,pcpu,rss,etime,command"],
                                    text=True, errors="replace", timeout=4)
    jobs = []
    for line in output.splitlines()[1:]:
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, cpu, rss, uptime, cmd = parts
        if not re.match(r"^(?:\S*/)?[Pp]ython[0-9.]*\s", cmd):
            continue
        match = re.search(r"(?:pipeline\.plains\.|scripts/|/plains/)(train\w*|build_\w*archive\w*)\b", cmd)
        if match:
            jobs.append((match[1].startswith("build"), -float(cpu), pid, int(rss), uptime, cmd))
    record = dict(state="idle", checked=int(time.time()), jobs=len(jobs))
    if jobs:
        prep, cpu, pid, rss, uptime, cmd = min(jobs)
        record.update(state="preparing" if prep else "training", cpu=-cpu,
                      gib=round(rss / 1048576, 2), uptime=uptime)
        path = stdout_path(pid)
        if "train_plains_v9" in cmd and "--members" not in cmd:
            record["members"] = 3  # train_plains_v9 argparse default
    else:
        paths = [p for p in (ROOT / "training").glob("*.log") if not p.is_symlink() and p.is_file()]
        archive = ROOT / "atms_temp_v1/build_6h.log"
        if archive.is_file() and not archive.is_symlink():
            paths.append(archive)
        path = max(paths, key=lambda p: p.stat().st_mtime, default=None)
    if path:
        record.update(read_log(path))
    return record


if __name__ == "__main__":
    print(json.dumps(sample(), allow_nan=False))
