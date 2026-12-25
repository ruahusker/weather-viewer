"""Build the static WX Viewer radar comparison from the reviewed figures and scores.

Run this file with --maps-only for the early comparison. For the full report,
first run build_hours.py here, then this file without arguments.
"""

import argparse
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
MAPS = HERE.parent / "fart-radar-detail"
PUBLIC = HERE.parents[1] / "web" / "static" / "fart-radar"


def publish(path: Path, data: bytes) -> None:
    """Replace each asset atomically and leave identical files untouched."""
    if path.is_file() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        tmp = Path(stream.name)
    try:
        tmp.chmod(0o644)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def embed(page: str, path: Path) -> str:
    """Keep each interactive page usable without loading a separate data script."""
    tag = f'<script src="{path.name}"></script>'
    script = path.read_text(encoding="utf-8")
    if tag not in page or "</script" in script.lower():
        raise ValueError(f"Unexpected script markup in {path}")
    return page.replace(tag, f"<script>\n{script}\n</script>")


def build(full: bool, destination: Path = PUBLIC) -> None:
    """Only copy the screenshots, station summaries and radar counts used here."""
    maps = embed((MAPS / "compare.html").read_text(), MAPS / "cases.js")
    maps = maps.replace("../../web/static/fonts/", "../fonts/")
    maps = maps.replace("../fart-verification-20261223/", "")
    files = set(re.findall(r'"([0-9]{2}z-[0-9a-z-]+\.(?:png|csv))"', maps))
    assets = {name: (MAPS / name).read_bytes() for name in files}
    assets["early-05z.png"] = (HERE / "early-05z.png").read_bytes()
    if full:
        for group in ("dec24", "rollout"):
            for kind in ("echo", "surface", "evidence"):
                name = f"{group}-{kind}.csv"
                assets[name] = (HERE / name).read_bytes()
        for name in ("series-02z.png", "series-05z.png"):
            assets[name] = (HERE / name).read_bytes()
        hours = (HERE / "hours.html").read_text()
        for name in ("hours-data.js", "hours.js"):
            hours = embed(hours, HERE / name)
        hours = hours.replace("../fart-radar-detail/compare.html", "compare.html")
        hours = hours.replace(
            'href="../fart-hrrr-verification-20261223.md">Results and methods',
            'href="/static/plains.html">FART model guide',
        )
        assets["hours.html"] = hours.encode()
    elif 'href="hours.html"' in maps:
        raise ValueError("The comparison now includes all hours. Build the full report.")
    destination.mkdir(exist_ok=True, parents=True)
    for name, data in assets.items():
        publish(destination / name, data)
    publish(destination / "compare.html", maps.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-only", action="store_true")
    build(full=not parser.parse_args().maps_only)
