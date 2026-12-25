"""Build the standalone viewer's data from the audited, comparison-only CSVs."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).parent
COLUMNS = ("FART", "HRRR")
RADAR = ("reflectivity", "refl_1km")
SURFACE = ("precip_in", "temp_F", "dew_F", "speed_mph")
STAMP = "%Y%m%d%H"


def records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def frame_key(row: dict) -> tuple[str, int, str]:
    issue = datetime.strptime(row["issue"], STAMP)
    lead = int(row["lead"])
    assert issue.strftime("%Y%m%d") == "20261224" and issue.hour in (2, 3, 4, 5)
    assert 1 <= lead <= 12
    assert (issue + timedelta(hours=lead)).strftime(STAMP) == row["valid"]
    return row["issue"], lead, row["valid"]


def add_sample(frame: dict, row: dict, radar: bool) -> None:
    """Store paired statistics with explicit denominator and unit checks."""
    name, model = row["field"], row["model"]
    assert model in COLUMNS and name in (RADAR if radar else SURFACE)
    if radar:
        assert row["source"] == "published" and row["dbz"] in ("20", "35", "45")
        name += "-" + row["dbz"]
    field = frame.setdefault(name, {})
    assert model not in field
    count = int(row["valid_pixels"] if radar else row["pairs"])
    assert count > 0 and field.setdefault("pairs", count) == count
    scores = {}
    if radar:
        boxes = int(row["valid_boxes"])
        assert field.setdefault("boxes", boxes) == boxes and 0 < boxes <= count
        num, den = float(row["num"]), float(row["den"])
        if den > 0:
            assert 0 <= num <= den and isclose(float(row["FSS_33km"]), num / den)
        scores["area"] = num / den if den > 0 else None
    else:
        mae = float(row["absolute_error_sum"]) / count
        assert mae >= 0 and isclose(mae, float(row["MAE"]))
        scores["mae"] = mae
        scores["bias"] = float(row["bias_sum"]) / count
    if radar or name == "precip_in":
        hits, misses, false = [int(row[x]) for x in ("hits", "misses", "false_alarms")]
        assert min(hits, misses, false) >= 0 and hits + misses + false <= count
        assert field.setdefault("events", hits + misses) == hits + misses
        if radar:
            assert int(row["events"]) == hits + misses
            if hits + misses + false:
                assert isclose(float(row["CSI"]), hits / (hits + misses + false))
        scores.update(hits=hits, misses=misses, false=false)
    field[model] = scores


def build(sources: list[tuple[Path, str]], target: Path, *, complete: bool) -> None:
    runs = {}
    for folder, group in sources:
        proof = [frame_key(row) for row in records(folder / f"{group}-evidence.csv")]
        assert len(proof) == len(set(proof))
        for issue, lead, valid in proof:
            assert (issue.endswith("05")) == (group == "rollout")
            by_lead = runs.setdefault(issue, {})
            assert lead not in by_lead
            by_lead[lead] = {"valid": valid}
        for kind in ("surface", "echo"):
            for row in records(folder / f"{group}-{kind}.csv"):
                frame = frame_key(row)
                assert frame in proof
                add_sample(runs[frame[0]][frame[1]], row, kind == "echo")

    layers = set(SURFACE) | {f"{name}-{n}" for name in RADAR for n in (20, 35, 45)}
    payload = {}
    for issue, leads in sorted(runs.items()):
        assert sorted(leads) == list(range(1, len(leads) + 1))
        if complete:
            assert len(leads) == 12
        for frame in leads.values():
            assert set(frame) == layers | {"valid"}
            assert all(model in frame[field] for field in layers for model in COLUMNS)
        payload[issue] = [leads[k] for k in sorted(leads)]
    if complete:
        assert len(payload) == 4
    assert payload
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    target.write_text("'use strict';\n\nconst wxComparisons = " + data + ";\n", encoding="utf-8")


if __name__ == "__main__":
    build([(HERE, "dec24"), (HERE, "rollout")], HERE / "hours-data.js", complete=True)

