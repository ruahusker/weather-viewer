"""Compare the visible F03/F04 change and the stages of the same F04 field.

This diagnostic measures the 20, 21 and 22 UTC radar samples only. Preserve the
current r29a outputs while available. No current forecast is read before the
new national experiment is sealed. Nothing here feeds a forecast or training.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import grids, refl_gen
from scripts.fart_agent import national_evaluate as verification
from scripts.fart_agent import national_packet as trial
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.score_live import image
from scripts.fart_storm import archive
from scripts.fart_unified import handoff_diagnosis as original
from scripts.fart_unified import handoff_fields as issued
from scripts.fart_unified import handoff_placement as paired

LOG = logging.getLogger(__name__)
PRIOR = "c27d32a982f9903c9aed737f4304511522802cd9d85b769b0cd05c8439dd4dfd"
STAGES = "d4f215da01feb0f3e0714f80afa83de64f70d5d33f189ad6275f08f4f16d9486"
ISSUES = (16, 17, 18, 19)
VALID = (20, 21, 22)
KEYS = ("reflectivity", "refl_1km")
TREES = ((16, 4), (16, 5), (16, 6), (18, 4))
ORDER = ("tracked", "filtered", "final")


def valid_leads(hour: int) -> tuple[int, ...]:
    if hour not in ISSUES:
        raise ValueError("Different operational run")
    return tuple(h for h in (3, 4) if h + hour in VALID)


def before_final(
    data: Path, hour: int, lead: int, issued_map: np.ndarray
) -> tuple[list, str]:
    if (hour, lead) not in TREES or digest(
        Path(refl_gen.__file__)
    ) != original.GENERATOR:
        raise ValueError("Unregistered processing stage")
    stamp = issued.DAY + str(hour)
    path = data / "plains/experiments/tracked" / stamp / f"f{lead:02d}.npz"
    if path.is_symlink():
        raise ValueError("Unexpected tracking file")
    with np.load(path, allow_pickle=False) as z:
        if str(z["issue"]) != stamp or int(z["lead"]) != lead:
            raise ValueError("Different lead")
        tracked, final = z["tracked"], z["composite"]
    if (
        not np.array_equal(final, issued_map)
        or not np.isfinite(tracked).all()
        or not np.isfinite(final).all()
    ):
        raise ValueError("Saved stage differs from delivered forecast")
    active = grid.mask()
    field = np.full(active.shape, -32, dtype="f")
    field[active] = tracked
    smooth = refl_gen.despeckle_input_dbz(field)[active]
    return [tracked, smooth, final], digest(path)


def snapshot(root: Path, data: Path, seal: str) -> str:
    cv2.setNumThreads(1)
    home = issued.folder(root)
    verification.sealed(home.parent / "national-18", seal)
    prior = archive.read(home / "stages-16z.json", STAGES)["stages"][issued.DAY + "16"][
        "hours"
    ]
    saved = original.inputs(root, PRIOR)
    start = datetime.now(UTC)
    if not trial.VALID[0] <= start < trial.VALID[1]:
        raise ValueError("Freeze after 19Z and before the 20Z observation")
    dest = home / "late-stages"
    dest.mkdir(exist_ok=True)
    info = {}
    for hour in ISSUES:
        stamp = issued.DAY + str(hour)
        when = trial.START.replace(hour=hour)
        read = grids.Reader(data / "plains/grids", stamp)
        if not read.extended or read.ready < max(valid_leads(hour)):
            raise ValueError("Incomplete operational fields")
        for lead in valid_leads(hour):
            for name in KEYS:
                source = data / "rendered/plains" / stamp / name / f"f{lead:02d}.webp"
                at = datetime.fromtimestamp(source.stat().st_mtime, UTC)
                if not when <= at <= start:
                    raise ValueError("Unissued comparison")
                values = read._row(name, lead)
                if not np.isfinite(values).all() or values.shape != (trial.COUNT,):
                    raise ValueError("Incomplete weather")
                if hour == 16 and not np.array_equal(
                    issued.load(home / "issued", saved, stamp, name, lead), values
                ):
                    raise ValueError("Archive mismatch")
                path = dest / f"{stamp}-{name}-{lead:02d}.npz"
                info[path.name] = {
                    "array": issued.save(path, {"values": values}),
                    "webp": digest(source),
                    "time": at.isoformat(),
                }
        for source, lead in TREES:
            if source != hour:
                continue
            values = read._row("reflectivity", lead)
            layers, sig = before_final(data, hour, lead, values)
            if hour == 16 and (
                sig != prior[str(lead)]["signature"]
                or [original.area(z) for z in layers] != prior[str(lead)]["area"]
            ):
                raise ValueError("Earlier stages differ")
            path = dest / f"{stamp}-stages-{lead:02d}.npz"
            info[path.name] = {
                "array": issued.save(path, dict(zip(ORDER, layers, strict=True))),
                "raw": sig,
            }
    finish = datetime.now(UTC)
    if finish >= trial.VALID[1]:
        raise ValueError("Late freeze")
    return freeze(
        dest / "issued.json",
        {
            "maps": info,
            "exclusion": seal,
            "source": digest(Path(__file__)),
            "saved": finish.isoformat(),
        },
    )


def frame(path: Path, maps: dict, name: str) -> dict:
    source = path / name
    if source.is_symlink() or digest(source) != maps[name]["array"]:
        raise ValueError("Map changed")
    with np.load(source, allow_pickle=False) as z:
        return {k: image(z[k]) for k in z}


def checks(y: np.ndarray, fields: dict, seed: int) -> dict:
    """Check both stage changes controlling for wet-area differences."""
    if set(fields) != set(ORDER):
        raise ValueError("Missing forecast stage")
    rows = {}
    for older, newer in (
        ("tracked", "filtered"),
        ("filtered", "final"),
        ("tracked", "final"),
    ):
        rows[older + "-" + newer] = paired.placement(
            y, np.stack([fields[older], fields[newer]]), seed
        )
    return rows


def evaluate(root: Path, pin: str, previous: str) -> str:
    home = issued.folder(root)
    folder = home / "late-stages"
    capture = archive.read(folder / "issued.json", pin)
    report = archive.read(home / "placement-19.json", previous)
    if (
        datetime.fromisoformat(capture["saved"]) >= trial.VALID[1]
        or capture["source"] != digest(Path(__file__))
        or report["source"] != digest(Path(paired.__file__))
        or report["extra"] != PRIOR
        or tuple(report["records"]) != paired.PRIOR + paired.TODAY[:6]
    ):
        raise ValueError("Unexpected prior scores")
    records = report["records"].copy()
    stages = {}
    for hour in VALID:
        stamp = issued.DAY + str(hour)
        y, p = verification.observe(
            home.parent / "national-18", trial.START.replace(hour=hour)
        )
        row = {"observation": p}
        for k in KEYS:
            truth = image(y[k])
            paths = [f"{issued.DAY}{hour - h}-{k}-{h:02d}.npz" for h in (3, 4)]
            arms = np.stack(
                [frame(folder, capture["maps"], path)["values"] for path in paths]
            )
            row[k] = {
                "proof": [capture["maps"][path]["array"] for path in paths],
                **paired.placement(truth, arms, int(stamp)),
            }
        records[stamp] = row
        for source, lead in TREES:
            if source + lead == hour:
                name = f"{issued.DAY}{source}-stages-{lead:02d}.npz"
                fields = frame(folder, capture["maps"], name)
                stages[name] = checks(image(y["reflectivity"]), fields, int(stamp))
                if lead == 4:
                    for d in map(str, paired.LIMITS):
                        if (
                            stages[name]["tracked-final"][d][1][0]
                            != row["reflectivity"][d][1][0]
                        ):
                            raise ValueError("Different final F04 counts")
    return freeze(
        home / "placement-22.json",
        {
            "records": records,
            "stages": stages,
            "source": digest(Path(__file__)),
            "prior": previous,
            "capture": pin,
            "order": ["F03", "F04"],
            "comparisons": ["raw", "same-area"],
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    sub = p.add_subparsers(dest="action", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("seal")
    snap.add_argument("--data", type=Path, default=Path("data"))
    score = sub.add_parser("evaluate")
    score.add_argument("pin")
    score.add_argument("previous")
    args = vars(p.parse_args())
    fn = snapshot if args.pop("action") == "snapshot" else evaluate
    LOG.info("Evidence %s", fn(**args))
