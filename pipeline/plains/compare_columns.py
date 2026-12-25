"""Pair two independent balloon verifications on the same launches and levels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .compare_versions import weekly_intervals


class FlightLosses:
    """Retain station-level masks because a pressure surface may be below ground."""

    def __init__(self) -> None:
        self.errors: dict[str, np.ndarray] = {}
        self.reports = hashlib.sha256()

    def add(
        self,
        name: str,
        actual: np.ndarray,
        prediction: np.ndarray,
        previous: np.ndarray,
        linear: np.ndarray | None = None,
        *,
        vector: bool = False,
    ) -> None:
        """Follow the same eligibility and wind-vector conventions as verify_columns."""
        if (
            name in self.errors
            or actual.shape != prediction.shape
            or actual.shape != previous.shape
        ):
            raise ValueError("Duplicate or misaligned sounding field")
        if actual.ndim != 3 + int(vector) or (vector and actual.shape[-1] != 2):
            raise ValueError(
                "Expected issue, launch, station and optional two-component wind"
            )
        valid = np.isfinite(actual) & np.isfinite(previous)
        self.reports.update(name.encode("ascii"))
        self.reports.update(np.packbits(valid).tobytes())
        self.reports.update(actual[valid].astype("<f4").tobytes())
        self.reports.update(previous[valid].astype("<f4").tobytes())
        if linear is not None:
            if linear.shape != actual.shape:
                raise ValueError("Incompatible linear interpolation")
            valid &= np.isfinite(linear)
        valid &= np.isfinite(prediction)
        delta = np.where(valid, prediction - actual, np.nan)
        loss = np.linalg.norm(delta, axis=-1) if vector else np.abs(delta)
        self.errors[name] = loss.astype(np.float32)

    def save(
        self, path: Path, issues: np.ndarray, leads: np.ndarray, report: dict
    ) -> None:
        if report["selection"] or not self.errors:
            raise ValueError("Need independent sounding verification")
        losses = np.stack(list(self.errors.values()), axis=-1)
        if losses.shape[:3] != (*leads.shape, len(report["sites"])) or len(
            issues
        ) != len(leads):
            raise ValueError("Inconsistent sounding coordinates")
        with path.open("wb") as out:
            np.savez_compressed(
                out,
                issues=issues,
                leads=leads,
                sites=report["sites"],
                metrics=list(self.errors),
                losses=losses,
                reports=self.reports.hexdigest(),
                source=json.dumps(report["source"]),
            )


def compare(reference: Path, candidate: Path) -> dict:
    """Use only paired finite errors and report the number dropped from each side."""
    with (
        np.load(reference, allow_pickle=False) as a,
        np.load(candidate, allow_pickle=False) as b,
    ):
        for key in ("reports", "issues", "leads", "sites", "metrics"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Unpaired sounding verification, different {key}")
        issues, leads, sites, metrics = (
            a[k] for k in ("issues", "leads", "sites", "metrics")
        )
        before, after = a["losses"], b["losses"]
        sources = [json.loads(str(item["source"])) for item in (a, b)]
        digest = str(a["reports"])
    if (
        any(
            x.ndim != 1 or not len(x) or len(x) != len(np.unique(x))
            for x in (issues, sites, metrics)
        )
        or np.any(np.diff(issues) <= 0)
        or leads.ndim != 2
        or len(leads) != len(issues)
        or not leads.shape[1]
        or np.any((issues[:, None] + leads) % 12)
        or np.any(np.diff(leads, axis=1) != 12)
        or np.any((leads[:, 0] < 1) | (leads[:, 0] > 12))
        or any(
            x.shape != (*leads.shape, len(sites), len(metrics))
            or np.isinf(x).any()
            or (x < 0).any()
            for x in (before, after)
        )
    ):
        raise ValueError("Invalid sounding losses or flight schedule")
    common = np.isfinite(before) & np.isfinite(after)
    x, y = (
        np.where(common, m, 0).sum(axis=2, dtype=np.float64) for m in (before, after)
    )
    paired = common.sum(axis=2)
    lost = [np.isfinite(m).sum(axis=2) - paired for m in (before, after)]
    horizon = 12 * leads.shape[1]
    groups = [
        (1, 6),
        (7, 12),
        *((h - 11, h) for h in range(24, horizon + 1, 12)),
        (1, horizon),
    ]
    result = {}
    for lo, hi in groups:
        use = ((leads >= lo) & (leads <= hi))[..., None]
        totals, a_loss, b_loss, a_only, b_only = (
            (use * m).sum(axis=1) for m in (paired, x, y, *lost)
        )
        interval = weekly_intervals(issues, a_loss - b_loss, totals)
        rows = {}
        for j, key in enumerate(metrics.tolist()):
            n = int(totals[:, j].sum())
            row = {
                "pairs": n,
                "reference_only": int(a_only[:, j].sum()),
                "candidate_only": int(b_only[:, j].sum()),
            }
            if n:
                start, end = (
                    float(a_loss[:, j].sum() / n),
                    float(b_loss[:, j].sum() / n),
                )
                row.update(reference=start, candidate=end, error_reduction=start - end)
                if j in interval:
                    row["interval95"] = interval[j]
            rows[key] = row
        result[f"{lo}-{hi}"] = rows
    return {
        "starts": len(issues),
        "sites": len(sites),
        "groups": result,
        "sources": sources,
        "reports_sha256": digest,
        "weeks": len(np.unique((issues - issues[0]) // 168)),
        "method": "Paired forecast errors at 00 and 12 UTC launches. Positive reduction favors the candidate. "
        "Intervals use 1,200 resamples of whole issue weeks.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(compare(args.reference, args.candidate), allow_nan=False, indent=2)
    )
