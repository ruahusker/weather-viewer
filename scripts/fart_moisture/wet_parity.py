"""Exercise the public and joint QPF paths with the same saved FART-only site inputs."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import conditions, precip, wet_day
from scripts.fart_moisture import rain_amount, rain_samples
from scripts.fart_moisture.forecasts import BASE, check, sha

LOG = logging.getLogger(__name__)
ARCHIVE = "5b3f52ba2d3385609031c656e704b59d7f3b3ca31743da2fda894c4b87d04175"
SITE_LEADS = {1, 2, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48, 54, 60}


def run(source: Path, root: Path) -> dict:
    path = root / "hourly-2026.npy"
    if sha(path) != ARCHIVE:
        raise ValueError("Unknown hourly input archive")
    hourly = np.load(path, mmap_mode="r", allow_pickle=False)
    cases = np.load(
        source / "blend/test_hydro/cases.npy", mmap_mode="r", allow_pickle=False
    )
    check(BASE)
    folder = BASE.parent / "fart-qpf-fast-v1"
    qpf = conditions.QPFFastCompanion(folder, check(folder), {})
    rain = precip.Precipitation.load(BASE / "precip.pt")
    pipe = conditions.Conditions(None, None, None, None, qpf=qpf)
    offset = 0
    worst = before = after = 0.0
    seen = set()
    for i in range(0, len(cases), rain_samples.BLOCK):
        rows = cases[i : i + rain_samples.BLOCK]
        rows = rows[np.isfinite(rows["y"][:, 4])]
        if not len(rows):
            continue
        reference = hourly[offset : offset + len(rows)]
        x, prior = (rows[key].astype("f") for key in ("x", "prior"))
        np.testing.assert_array_equal(reference["lead"], rows["lead"])
        np.testing.assert_array_equal(reference["valid"], rows["start"] + rows["lead"])
        weather = np.zeros((len(rows), 18), "f")
        weather[:, precip.PRIOR] = prior
        prediction = rain.predict(x, prior)
        final, tails = rain.update(rows["lead"], weather, prediction)
        start = time.process_time()
        old = qpf.predict(x, prior)
        before += time.process_time() - start
        start = time.process_time()
        rate, aux = qpf.distribution(x, prior)
        after += time.process_time() - start
        np.testing.assert_array_equal(rate, old)
        for field, v in [
            ("amount", rate),
            ("pop", final[:, 10]),
            ("tenth", tails[:, 1]),
            ("half", tails[:, 2]),
            ("tenth_q", aux[:, 0]),
            ("half_q", aux[:, 1]),
            ("lower_sum", aux[:, 2]),
        ]:
            np.testing.assert_array_equal(reference[field], v)
        expected = rain_amount.ALTERNATIVES["mean"].predict(
            *(
                reference[k]
                for k in (
                    "lead",
                    "pop",
                    "tenth",
                    "half",
                    "amount",
                    "tenth_q",
                    "half_q",
                    "expected",
                    "lower_sum",
                )
            )
        )[0]
        for lead in np.unique(rows["lead"]):
            idx = np.flatnonzero(rows["lead"] == lead)
            pipe.wet_lead = int(lead)
            pipe.wet_distribution = aux[idx]
            pipe.predicted = prediction[idx]
            actual = pipe.wet_input(int(lead), final[idx])
            seen.add(int(lead))
            worst = max(worst, float(abs(actual - expected[idx]).max()))
        offset += len(rows)
        if i % (rain_samples.BLOCK * 32) == 0:
            LOG.info("%s rows. Max water difference %.9f in", offset, worst)
    if offset != len(hourly) or seen != SITE_LEADS or worst > 2e-6:
        raise ValueError(f"Unverified wet-day coverage {offset}, {worst}")
    return {
        "source": ARCHIVE,
        "rows": offset,
        "leads": sorted(seen),
        "hourly_qpf_changes": 0,
        "max_auxiliary_error_in": worst,
        "method": sha(Path(wet_day.__file__)),
        "conditions": sha(Path(conditions.__file__)),
        "seconds_existing": before,
        "seconds_joint": after,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("amounts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    proof = run(args.source, args.amounts)
    args.output.write_text(
        json.dumps(proof, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    LOG.info("Verified %s rows, hourly QPF unchanged", proof["rows"])
