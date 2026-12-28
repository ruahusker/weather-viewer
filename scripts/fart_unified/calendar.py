"""Select the same storms from several earlier launches without using their weather."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pipeline.plains import radar_history, storm_dates
from pipeline.plains import storm_spatial as spatial
from pipeline.plains.observations import instant


@dataclass(frozen=True, order=True)
class Case:
    t: int
    radar: str
    lead: int
    day: int
    rank: int
    source_t: int

    @property
    def split(self) -> str:
        return "train" if self.day < 20250101 else "development"

    def path(self) -> Path:
        if self.rank == 0:
            return spatial.BASE.parent / "v1" / f"{self.day}.npz"
        return (
            spatial.directory(self.split, self.rank - 1) / "volume" / f"{self.day}.npz"
        )

    def sweeps(self, root: Path) -> Path:
        if self.t != self.source_t:
            return launch_path(root, self.t, self.radar)
        home = (
            radar_history.TILES
            if self.rank == 0
            else spatial.directory(self.split, self.rank - 1) / "base"
        )
        return home / f"{self.day}_{self.radar}.npz"


def launch_path(root: Path, t: int, radar: str) -> Path:
    if radar not in spatial.ANTENNAS or instant(t).year not in range(2020, 2026):
        raise ValueError("Development calendar only")
    return root / "unified/launch" / str(t) / f"{radar}.npz"


def roster() -> dict[int, int]:
    return {int(t): int(day) for day, t, _ in storm_dates.schedule() if day < 20260000}


def proposals() -> dict[int, list[Case]]:
    """All pre-existing Level II sites. Eligibility uses file existence, never echo content."""
    times = roster()
    out: dict[int, list[Case]] = defaultdict(list)
    for day, source, lead in storm_dates.schedule().tolist():
        if day >= 20260000:
            continue
        d = datetime.strptime(str(day), "%Y%m%d").date()
        if not 0 < (instant(source).date() - d).days + 1 <= 2:
            raise ValueError("Unexpected launch clock")
        sites = (radar_history.chosen_site(d),) + spatial.sites(d)
        for rank, site in enumerate(sites):
            first = Case(source, site, lead, day, rank, source)
            if not first.path().is_file():
                continue
            for t in range(source, source + lead - 61, -4):
                if t not in times or (times[t] < 20250101) != (day < 20250101):
                    continue
                obj = Case(t, site, source + lead - t, day, rank, source)
                if not (1 <= obj.lead <= 60 and instant(t + obj.lead).year == d.year):
                    continue
                out[t].append(obj)
    if any(len(set(v)) != len(v) for v in out.values()):
        raise ValueError("Duplicate training rows")
    return {k: sorted(v) for k, v in sorted(out.items())}
