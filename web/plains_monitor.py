"""Small, read-only snapshots for the FART section of WX Viewer Monitor."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pipeline.plains.retention import limit, runs
from pipeline.plains.service import MINUTES, NATIONAL_WINDOW

MEMBERS = (("full", "Upstream"), ("adv", "Adaptive"), ("third", "Evolution"))
# These are the finite runs in scripts/train_84.sh. A real step counter
# supersedes the planned length as soon as that member begins reporting.
LONG_STEPS = {"full": 12000, "adv": 12000, "third": 13500}
STEPS = re.compile(rb"(?m)^\d{4}-\d{2}-\d{2} [0-9:,]+ step (\d{1,9})/(\d{1,9}) lr ")
AIR_STEPS = re.compile(
    rb"(?m)^\d{4}-\d{2}-\d{2} [0-9:,]+ Air (\d{1,9})/(\d{1,9}), loss "
)
WAITING = re.compile(rb"Waiting for Metal GPU from saved step (\d{1,9})")
DEVICES = re.compile(rb"Neural network training device (cpu|mps)")
PHASES = {"observations", "forecast", "render", "check"}
SPECIALISTS = {
    "precip": (("", "Precipitation"),),
    "residual": (("Surface", "Surface"),),
    "snow": (("", "Snow depth"),),
    "window": (("Windows", "6 h echoes"),),
    "sensors": (
        ("echo", "Echo odds"),
        ("radar", "Radar"),
        ("satellite", "Satellite"),
        ("flash", "Lightning"),
        ("glm", "GLM"),
        ("Radar intensity", "Echo strength"),
    ),
    "water": (("Step", "Snow water"),),
    "flash-power": (("mps flash activity", "Flash activity"),),
    "gusts": (("Gust distribution", "Wind gusts"),),
}
LOG_STEP = re.compile(
    rb"(?m)^\d{4}-\d{2}-\d{2} [0-9:,]+ (?:([A-Za-z ]{1,25}) )?(\d{1,8})/(\d{1,8}) "
)
SCAN_STEP = re.compile(
    rb"(?m)^\d{4}-\d{2}-\d{2} [0-9:,]+ (\d{1,6})/(\d{1,6}) \d{4}-\d\d-\d\d .*? (incomplete|complete)$"
)
VERSION = re.compile(r"fart-conus-[a-z0-9-]{1,40}")


def _read(path: Path, limit: int = 262144) -> dict:
    try:
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
            if len(raw) > limit:
                return {}
            obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _tail(path: Path, limit: int = 8192) -> tuple[bytes, float]:
    """Bound I/O while a forecast or a training job has the file open."""
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - limit))
            return stream.read(limit), path.stat().st_mtime
    except OSError:
        return b"", 0.0


def _member(
    training_dir: Path, logs: Path, key: str, label: str, now: float, prefix: str = ""
) -> dict | None:
    # A checkpoint confirms the final validation. Between checkpoints use the
    # last complete step message. Neither loss values nor log text leave the host.
    scores, checked = _tail(training_dir / key / "scores.jsonl")
    step = total = 0
    device = None
    air = key.startswith("air-")
    for line in reversed(scores.splitlines()):
        try:
            item = json.loads(line)
            step, total = int(item["step"]), int(item["steps"])
            device = item.get("device")
            break
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
    done = 0 < total == step
    log, updated = _tail(logs / f"{prefix}{key}.log", 65536)
    matches = (AIR_STEPS if air else STEPS).findall(log)
    if not done and matches and updated >= checked:
        at, end = map(int, matches[-1])
        if (not total or total == end) and step <= at <= end:
            step, total, checked = at, end, updated
    if air and step == total and matches:
        done = b" Development " in log.rsplit(b" Air ", 1)[-1]
    queued = WAITING.search(log.splitlines()[-1]) if log.splitlines() else None
    if queued and updated >= checked:
        # Only completed checkpoints can be resumed on a different device.
        step, checked = int(queued[1]), updated
    if not 0 < step <= total <= 100_000_000:
        return None
    # The national trainer reports steps every few seconds and is mirrored
    # twice a minute. A disconnected host cannot confirm ongoing GPU activity.
    recent = now - checked < (300 if prefix == "us-" else 1800)
    status = "complete" if done else "training" if recent else "quiet"
    devices = DEVICES.findall(log)
    if devices:
        device = devices[-1].decode("ascii")
    if queued and not done:
        status, device = "queued", "mps"
    if status == "training" and log.rfind(b"Pausing training on macOS") > log.rfind(
        b"Thermal pause ended"
    ):
        status = "cooling"
    return {
        "name": label,
        "step": step,
        "total": total,
        "status": status,
        "updated": int(checked),
        "device": "GPU" if device == "mps" else "CPU" if device == "cpu" else None,
    }


def _specialists(logs: Path, now: float) -> dict:
    """Keep separate units for optimizer steps and observation windows checked."""
    extra = []
    for source, definitions in SPECIALISTS.items():
        log, updated = _tail(logs / f"us-select-{source}.log", 65536)
        if not log:
            continue
        devices = DEVICES.findall(log)
        device = ("GPU" if devices[-1] == b"mps" else "CPU") if devices else None
        by_name = {
            key.decode(): (int(num), int(end))
            for key, num, end in LOG_STEP.findall(log)
        }
        for key, name in definitions:
            step, total = by_name.get(key, (0, 0))
            if not 0 < step <= total:
                continue
            state = "training" if -60 <= now - updated < 300 else "quiet"
            if step == total:
                state = "complete"
            elif b"Traceback (most recent call last)" in log:
                state = "stopped"
            elif log.rfind(b"Pausing training on macOS") > log.rfind(
                b"Thermal pause ended"
            ):
                state = "cooling"
            extra.append(
                {
                    "name": name,
                    "step": step,
                    "total": total,
                    "updated": int(updated),
                    "device": device,
                    "status": state,
                }
            )
    extra.sort(key=lambda row: row["updated"], reverse=True)
    checks = []
    scans, updated = _tail(logs / "us-confirm-scans.log", 65536)
    rows = SCAN_STEP.findall(scans)
    if rows:
        step, total = map(int, rows[-1][:2])
        if 0 < step <= total:
            state = "checking" if -60 <= now - updated < 300 else "quiet"
            if step == total:
                state = "checked"
            result, when = _tail(logs / "us-confirm-short.log")
            outcome = re.findall(rb"Approved hours 1 to 3 only: (True|False)\b", result)
            if outcome and when >= updated and step == total:
                state = "passed" if outcome[-1] == b"True" else "held"
                updated = when
            checks.append(
                {
                    "name": "Lightning",
                    "step": step,
                    "total": total,
                    "status": state,
                    "updated": int(updated),
                }
            )
    for key, label, pattern in (
        ("test-gusts", "Wind gusts", rb" F1-60 (\d{1,10}) pairs, skills "),
        ("detail-check", "Radar detail", rb"Measured detail improved \w+, passes echo tests \w+, approved (True|False)\b"),
        ("track-check", "Storm tracks", rb"Measured detail improved \w+, passes echo tests \w+, tracking approved (True|False)\b"),
        ("expanded-check", "Additional radars", rb"Expanded radar forecast approved (True|False)\b"),
        (
            "rain-validate",
            "Rain recalibration",
            rb"Independent validation passed (True|False)\b",
        ),
    ):
        log, updated = _tail(logs / f"us-{key}.log")
        matched = re.findall(pattern, log)
        if matched:
            value = matched[-1]
            state = (
                "checked"
                if value.isdigit()
                else "passed"
                if value == b"True"
                else "held"
            )
            checks.append(
                {
                    "name": label,
                    "status": state,
                    "pairs": int(value) if value.isdigit() else None,
                    "updated": int(updated),
                }
            )
    for key, title, pattern, decision, unit in (
        ("verify84", "Hours 61–84", rb"test through F84, (\d{1,5})/(\d{1,5}) launches", rb"Extension eligible (True|False)", "runs"),
        ("stormverify", "Echo evolution", rb"Radar evaluation (\d{1,5})/(\d{1,5}) dates", rb"Radar verification\.json approved=(True|False)", "dates"),
        ("echo-verify", "First cloud blend", rb"Cloud evaluation (\d{1,5})/(\d{1,5}) dates", rb"Cloud forecast approved=(True|False)", "dates"),
        ("echo-retest", "Continental echoes", rb"Cloud evaluation (\d{1,5})/(\d{1,5}) dates", rb"Cloud forecast approved=(True|False)", "dates"),
        ("echo-paired", "Expanded cloud test", rb"Cloud evaluation (\d{1,5})/(\d{1,5}) launches", rb"Cloud forecast approved=(True|False)", "runs"),
    ):
        log, updated = _tail(logs / f"us-{key}.log", 65536)
        counts = list(re.finditer(pattern, log))
        outcomes = list(re.finditer(decision, log))
        if not counts:
            continue
        step, total = map(int, counts[-1].groups())
        if not 0 <= step <= total <= 20000 or total == 0:
            continue
        state = "checking" if -60 <= now - updated < 300 else "quiet"
        if outcomes and outcomes[-1].start() > counts[-1].end():
            state = "passed" if outcomes[-1][1] == b"True" else "held"
            step = total
        checks.append({
            "name": title, "status": state, "step": step, "total": total,
            "unit": unit, "updated": int(updated),
        })
    # The independent archive counts acquisition attempts, separate from the
    # successful dates and skill decision in the continental evaluation above.
    for key, title in (
        ("reserved", "New radar and GOES sample"),
        ("extra", "Additional training scans"),
        ("challenge", "Two daily test launches"),
    ):
        log, updated = _tail(logs / f"us-echo-{key}.log")
        progress = re.findall(rb"Reserved observations (\d{1,5})/(\d{1,5}) checked", log)
        if not progress:
            continue
        step, total = map(int, progress[-1])
        if 0 < step <= total <= 20000:
            checks.append({
                "name": title,
                "status": "checked" if step == total else "checking" if -60 <= now - updated < 300 else "quiet",
                "step": step, "total": total, "unit": "cases", "updated": int(updated),
            })
    report, _ = max((_tail(logs / name) for name in ("us-package.log", "us-package-v2a.log")), key=lambda pair: pair[1])
    package = re.findall(
        rb"Packaged [^\n]+/(fart-conus-[a-z0-9-]{1,40})$", report, re.MULTILINE
    )
    return {
        "specialists": extra,
        "checks": checks,
        "candidate": package[-1].decode() if package else None,
    }


RADAR_CASE = re.compile(
    rb"(?m)^\d{4}-\d\d-\d\d [\d:,]+ (\d{1,5})/(\d{1,5}) "
    rb"\d{4}-\d\d-\d\d \+(?:0[1-9]|1[0-2])h ([a-zA-Z ]{1,32})$"
)


def _extra_radar(logs: Path, now: float, *, held_out: bool = False) -> dict | None:
    """Report attempts to obtain radar scans without counting them as training."""
    steps = total = 0
    updated = 0.0
    states = set()
    split, slots, year = (
        ("check", range(2, 6), rb"2026") if held_out else ("train", range(2), rb"202[0-4]")
    )
    progress = re.compile(
        rb"(?m)^\d{4}-\d\d-\d\d [\d:,]+ (\d{1,5})/(\d{1,5}) "
        + year + rb"-\d\d-\d\d [A-Z0-9]{3} \+\d{1,2}h "
    )
    for i in slots:
        body, when = _tail(logs / f"us-radar-{split}{i}.log", 32768)
        marks = list(progress.finditer(body))
        if not marks:
            continue
        last = marks[-1]
        n, size = map(int, last.groups())
        if not 0 < n <= size <= 20000:
            continue
        after = body[last.end():]
        if b"Archive retrieval finished " in after:
            state = "complete"
            n = size
        elif b"Traceback (most recent call last)" in after:
            state = "stopped"
        else:
            state = "collecting" if -60 <= now - when < 300 else "quiet"
        states.add(state)
        steps += n
        total += size
        updated = max(updated, when)
    if not total:
        return None
    status = next(s for s in ("stopped", "quiet", "collecting", "complete") if s in states)
    return {"name": "Test sites" if held_out else "Extra sites", "unit": "radar cases checked", "step": steps,
            "total": total, "updated": int(updated), "status": status}


def _cloud_scans(logs: Path, now: float) -> dict | None:
    """Read the latest aggregate for the two-scan satellite archive."""
    body, updated = _tail(logs / "us-echo_satellite.log")
    matches = re.findall(rb"\b(\d+)/(\d+) checked, (\d+) usable,", body)
    for match in reversed(matches):
        checked, total, usable = map(int, match)
        if 0 <= usable <= checked <= total <= 20000 and total:
            return {
                "name": "GOES scans", "step": checked, "total": total, "usable": usable,
                "unit": "dates checked", "updated": int(updated),
                "status": "complete" if checked == total else "collecting" if now - updated < 300 else "quiet",
            }
    return None


def _echo_training(root: Path, logs: Path, fits: Path, now: float) -> dict | None:
    """Count unique attempted cases across a one-time handoff between hosts."""
    attempted, available = set(), set()
    count, updated = 0, 0.0
    paths = [root / f"us-storm-{k}.log" for k in ("first", "even", "odd")]
    paths.extend(logs / f"us-stormscan{k}.log" for k in ("a", "b", "c", "d", "retry"))
    for path in paths:
        body, at = _tail(path, 196608)
        for idx, total, outcome in RADAR_CASE.findall(body):
            i, end = int(idx), int(total)
            if not 0 < i <= end <= 20000 or count and end != count:
                continue
            count, updated = end, max(updated, at)
            attempted.add(i)
            if outcome in (b"cached", b"saved"):
                available.add(i)
    network = _member(fits, logs, "storm_growth", "Growth", now, "us-")
    regular = _member(fits, logs, "storm_growth_regular", "Growth 2", now, "us-")
    more = _extra_radar(logs, now)
    testing = _extra_radar(logs, now, held_out=True)
    expanded = _member(fits, logs, "storm_growth_expanded", "Growth 3", now, "us-")
    scans = _cloud_scans(logs, now)
    pilot = _member(fits, logs, "echo_background_pilot", "Cloud trial", now, "us-")
    background = _member(fits, logs, "echo_background", "Cloud echoes", now, "us-")
    motion = _member(fits, logs, "echo_motion", "Cloud motion", now, "us-")
    additional = _member(fits, logs, "echo_expanded", "Expanded cloud fit", now, "us-")
    if not count and not any((network, regular, more, expanded, testing, scans, pilot, background, motion, additional)):
        return None
    result = {"scanned": len(attempted), "matched": len(available), "total": count,
              "updated": int(updated), "network": network, "regular": regular,
              "extra_sites": more, "expanded": expanded, "test_sites": testing,
              "scans": scans, "pilot": pilot, "background": background, "motion": motion,
              "additional": additional}
    if count:
        result["status"] = "complete" if len(attempted) == count else "collecting" if now - updated < 300 else "quiet"
    return result


def training(root: Path, now: float) -> dict | None:
    """Report optimization steps separately from readiness of the next release."""
    # A single read-only mirror is populated by the finite Mac training run.
    # Never open remote connections or block a dashboard request on the trainer.
    mirror = root / "training" / "mac"
    remote = (mirror / "logs").is_dir()
    logs = mirror / "logs" if remote else root
    fits = mirror / "data/plains/training" if remote else root / "training"
    national = root / "conus/training/mac"
    conus = (national / "logs").is_dir()
    members = MEMBERS
    if conus:
        fits, logs = national / "data/plains/conus/training", national / "logs"
        remote = True
        members = (*MEMBERS, ("strict18", "Historical"))
    rows = [
        _member(fits, logs, key, label, now, "us-" if conus else "")
        for key, label in members
    ]
    if conus:
        for letter in "abcd":
            air = _member(
                fits, logs, f"air-{letter}", f"Air {letter.upper()}", now, "us-"
            )
            if air:
                rows.append(air)
    active = [r for r in rows if r]
    other = _specialists(logs, now) if conus else {}
    if conus:
        radar = _echo_training(root, logs, fits, now)
        if radar:
            other["radar_growth"] = radar
        long_jobs = [_member(fits, logs, "long84_" + key, label, now, "us-") for key, label in MEMBERS]
        if any(long_jobs):
            other["extension"] = [
                row or {"name": label, "device": None, "step": 0, "total": LONG_STEPS[key], "status": "planned", "updated": 0}
                for row, (key, label) in zip(long_jobs, MEMBERS, strict=True)
            ]
    if not active and not (other.get("specialists") or other.get("checks") or other.get("extension") or other.get("radar_growth")):
        return None
    stage = "training" if any(r["status"] == "training" for r in active) else "quiet"
    if any(r["status"] == "cooling" for r in active) and stage == "quiet":
        stage = "cooling"
    if all(r and r["status"] == "complete" for r in rows):
        stage = "trained"
        checks = (root / "conus" if conus else root) / "training" / "blend"
        for name, phase in (
            ("holdout.npz", "calibration"),
            ("calibration.npz", "selection"),
            ("test.npz", "testing"),
            ("report.json", "evaluated"),
        ):
            remote_check = fits / "blend" / name
            if conus and name == "calibration.npz":
                remote_check = remote_check.with_name("cv.json")
            if name in ("holdout.npz", "test.npz"):
                remote_check = remote_check.with_suffix(".json")
            if (checks / name).is_file() or (remote and remote_check.is_file()):
                stage = phase
    return {
        **other,
        "members": active,
        "domain": "conus" if conus else "regional",
        "host": "Mac" if remote else "Vibe",
        "stage": stage,
        "step": sum(r["step"] for r in active),
        "total": sum(r["total"] for r in active) if all(rows) else None,
    }


def _first_echo(directory: Path, meta: dict) -> dict | None:
    """Identify the method behind a published first-hour reflectivity map."""
    model = meta.get("plains")
    info = model.get("echo_evolution") if isinstance(model, dict) else None
    leads = meta.get("completed_fxx")
    if (
        not isinstance(info, dict) or info.get("first") != 1 or info.get("last") != 12
        or not isinstance(info.get("fields"), list) or "reflectivity" not in info["fields"]
        or not isinstance(leads, list) or leads[:2] != [0, 1]
        or not isinstance(meta.get("parameters"), list) or "reflectivity" not in meta["parameters"]
    ):
        return None
    if meta.get("is_complete") is not True:
        fields = meta.get("available")
        hours = fields.get("reflectivity") if isinstance(fields, dict) else None
        if not isinstance(hours, list) or 1 not in hours:
            return None
    try:
        if not (directory / "reflectivity" / "f01.webp").stat().st_size:
            return None
    except OSError:
        return None
    result = {
        "run": directory.name,
        "tracking": info.get("detail") == "bounded-advection-v2",
    }
    simulation = model.get("echo_domain")
    if isinstance(simulation, dict) and simulation.get("domain") == "continental":
        result["continental"] = True
    return result


def _latest(rendered: Path) -> dict | None:
    """Only show data from a completed, atomically visible map directory."""
    try:
        runs = sorted(
            (p for p in rendered.iterdir() if re.fullmatch(r"[0-9]{10}", p.name)),
            reverse=True,
        )
    except OSError:
        return None
    for directory in runs:
        # Six leads of live scores for every state can exceed 256 KiB.
        # Only expose aggregate status, never the nested station scores.
        meta = _read(directory / "run_meta.json", limit=2 * 1024 * 1024)
        if meta.get("run_id") != directory.name or meta.get("is_complete") is not True:
            continue
        try:
            init = datetime.strptime(directory.name, "%Y%m%d%H").replace(tzinfo=UTC)
            model = meta["plains"]
            obs = model["observations"]
            learning = model["learning"]
            daily = learning.get("daily")
            version = model.get("version")
            return {
                "version": version
                if isinstance(version, str) and VERSION.fullmatch(version)
                else None,
                "daily_adopted": _number(daily.get("adopted"))
                if isinstance(daily, dict)
                else None,
                "run": directory.name,
                "echo": _first_echo(directory, meta),
                "init": int(init.timestamp()),
                "published": int(
                    datetime.fromisoformat(meta["published_at"]).timestamp()
                ),
                "preview": bool(model["preview"]),
                "layers": len(meta["parameters"]),
                "frames": len(meta["completed_fxx"]),
                "domain": "conus" if model.get("domain") == "conus" else "regional",
                "cwop": _number(obs.get("cwop", {}).get("accepted")),
                "pressure": _number(obs.get("cwop", {}).get("pressure")),
                "surface": int(obs["surface"]),
                "balloons": int(obs["balloons"]),
                "radars": int(obs["radars"]),
                # Zero is an active decoder with no usable returns. Earlier
                # releases omit the count entirely when the input is disabled.
                "doppler": _number(obs["doppler_sites"])
                if "doppler_sites" in obs
                else None,
                "wind_levels": _number(obs.get("doppler_levels")),
                "volumes": _number(obs["volume_sites"])
                if "volume_sites" in obs
                else None,
                "satellite": bool(obs.get("satellite_end")),
                "lightning": bool(obs.get("glm_end"))
                if "glm" in (model.get("components") or ()) or obs.get("glm_end")
                else None,
                "issues": int(learning["issues"]),
                "corrections": int(learning["adopted"]),
                "recent": bool(obs.get("recent_errors", {}).get("applied")),
            }
        except (KeyError, ValueError, OverflowError, TypeError, AttributeError):
            continue
    return None


def _number(value: object) -> int:
    return int(value) if isinstance(value, (float, int)) and 0 <= value < 10**11 else 0


def pending_cycle(root: Path, latest: str | None, now: float) -> tuple[str, int] | None:
    """Show a fresh publisher on the model button before its first map exists."""
    job = _read(root / "publisher.json")
    if job.get("state") != "running" or not -5 <= now - _number(job.get("updated")) < 90:
        return None
    started = _number(job.get("started"))
    init = datetime.fromtimestamp(started, UTC).replace(minute=0, second=0, microsecond=0)
    stamp = init.strftime("%Y%m%d%H")
    horizon = job.get("horizon")
    if (
        job.get("stamp") != stamp or stamp <= (latest or "")
        or horizon not in (48, 60, 84)
        or not started <= now < min(started + _number(job.get("budget")), (init + NATIONAL_WINDOW).timestamp())
    ):
        return None
    return stamp, horizon


def _retention(root: Path, rendered: Path) -> dict | None:
    """Show the actual run pairs separately from telemetry about the last prune."""
    try:
        maps = runs(rendered, "run_meta.json")
        grids = runs(root / "grids", "index.json")
    except OSError:
        return None
    status = _read(root / "retention.json")
    removed = []
    for key in ("removed", "orphan_grids"):
        stamps = status.get(key)
        if isinstance(stamps, list):
            removed.extend(
                s
                for s in stamps
                if isinstance(s, str) and re.fullmatch(r"[0-9]{10}", s)
            )
    return {
        "limit": limit(),
        "paired": len(maps & grids),
        "unmatched": len(maps ^ grids),
        "removed": len(removed),
        "last_removed": max(removed, default=None),
        "checked": _number(status.get("updated")),
        "failures": _number(status.get("failures")),
    }


def snapshot(root: Path, rendered: Path, now: float | None = None) -> dict | None:
    """Separate the current publication attempt from the last usable run."""
    if not root.is_dir() and not rendered.is_dir():
        return None
    now = time.time() if now is None else now
    current = datetime.fromtimestamp(now, UTC).replace(
        minute=0, second=0, microsecond=0
    )
    stamp = current.strftime("%Y%m%d%H")
    latest = _latest(rendered)
    complete = bool(latest and latest["run"] == stamp)
    stale = bool(latest and now - latest["init"] > 3 * 3600)
    job = _read(root / "publisher.json")
    fresh = now - _number(job.get("updated"))
    started, finished = (_number(job.get(k)) for k in ("started", "finished"))
    previous = current - timedelta(hours=1)
    if (
        job.get("state") == "running"
        and job.get("stamp") == previous.strftime("%Y%m%d%H")
        and previous.timestamp() <= started < current.timestamp()
        and now < (previous + NATIONAL_WINDOW).timestamp()
        and not complete
        and (not latest or latest["run"] != job["stamp"])
    ):
        stamp = job["stamp"]
    same = job.get("stamp") == stamp
    running = same and job.get("state") == "running" and not complete
    error = same and job.get("state") in ("failed", "timeout") and not complete
    phase = "waiting"
    frames = 0
    expected = {84: 85, 60: 61, 48: 49}.get(job.get("horizon"), 49)
    if fresh > (660 if running else 90) or fresh < -60:
        phase = "offline"
    elif running:
        progress = _read(root / "progress.json")
        phase = "loading"
        if (
            progress.get("stamp") == stamp
            and _number(progress.get("updated")) >= started
            and str(progress.get("phase")) in PHASES
        ):
            phase = progress["phase"]
            frames = min(expected, _number(progress.get("frames")))
    elif error:
        phase = job["state"]
    elif complete:
        phase = "complete"
    elif now >= current.timestamp() + 52 * 60:
        phase = "missed"
    available_through = None
    updating_echo = None
    if running and frames and phase in ("render", "check"):
        # Staged frames can be ahead of the last hour visible to the viewer.
        meta = _read(rendered / stamp / "run_meta.json", limit=2 * 1024 * 1024)
        ready = meta.get("completed_fxx")
        if (
            meta.get("run_id") == stamp and meta.get("updating") is True
            and isinstance(ready, list) and 0 < len(ready) < expected
            and ready == list(range(len(ready)))
        ):
            available_through = len(ready) - 1
            updating_echo = _first_echo(rendered / stamp, meta)
    next_start = current + timedelta(hours=1, minutes=MINUTES[0])
    if not complete:
        for minute in MINUTES:
            at = current.replace(minute=minute)
            if at.timestamp() > now and (not same or minute > _number(job.get("slot"))):
                next_start = at
                break
    return {
        "phase": phase,
        "run": stamp,
        "frames": frames,
        "available_through": available_through,
        "updating_echo": updating_echo,
        "expected": expected,
        "attempt": MINUTES.index(job["slot"]) + 1
        if same and job.get("slot") in MINUTES
        else None,
        "elapsed": int(now - started)
        if running and started and phase != "offline"
        else None,
        "runtime": finished - started
        if latest and job.get("stamp") == latest["run"] and finished > started > 0
        else None,
        "next_start": None
        if running or phase == "offline"
        else int(next_start.timestamp()),
        "stale": stale,
        "latest": latest,
        "retention": _retention(root, rendered),
        "training": training(root, now),
    }


def dashboard_html(page: str) -> str:
    """Extend the Vibe response while preserving the Mac's shared dashboard file."""
    assets = (
        '<link rel="stylesheet" href="/static/css/plains-monitor.css?v=20261224-roll3">\n'
        '<script defer src="/static/js/plains-monitor.js?v=20261224-cloud4"></script>\n'
    )
    anchor = "window.__lastDashData = data;"
    event = "window.dispatchEvent(new CustomEvent('wx:dashboard', {detail: data}));"
    # The shared page is also used by installations without these categories.
    page = page.replace(
        "['Other data',",
        "['FART forecasts', disk.plains_forecasts],\n"
        "      ['FART archives & work', disk.plains_work],\n"
        "      ['FART experiments', disk.plains_research],\n"
        "      ['Other tests & benchmarks', disk.benchmarks],\n"
        "      ['Other data',",
        1,
    )
    return page.replace("</head>", assets + "</head>", 1).replace(
        anchor, anchor + "\n      " + event, 1
    )
