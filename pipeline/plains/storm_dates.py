"""Reproducible radar sample calendar shared by observations and FART replays."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

START = date(2020, 4, 4)
END = date(2026, 12, 17)


def design() -> list[tuple[date, int, int]]:
    """Spread leads and launch hours across seasons without inspecting weather."""
    rng = np.random.default_rng(84122026)
    jobs = []
    for start, end in (
        (START, date(2024, 12, 29)),
        (date(2025, 1, 4), date(2025, 12, 28)),
        (date(2026, 1, 4), END),
    ):
        for offset in range(0, (end - start).days, 12):
            for j, lead in enumerate(rng.permutation(12) + 1):
                day = start + timedelta(days=offset + j)
                if day < end:
                    launch = int(rng.choice([4, 8, 12, 16, 20, 24]))
                    jobs.append((day, launch, int(lead)))
    rng.shuffle(jobs)
    return jobs


def schedule() -> np.ndarray:
    """Keys are the original site selection day, issue hour since epoch, and forecast lead."""
    jobs = []
    for day, launch, lead in design():
        start = datetime.combine(day, datetime.min.time(), UTC)
        jobs.append(
            (int(day.strftime("%Y%m%d")), int(start.timestamp() // 3600) + launch, lead)
        )
    return np.array(jobs, np.int64)
