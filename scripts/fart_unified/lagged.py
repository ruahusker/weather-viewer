"""Reconstruct two *forecast* echoes from the same launch before each long window.

Preserve the exact noise spinup in the matched replay. Keep the intermediate
fields for its final two steps and reconstruct pressure tendencies from the
same archived station predictions. This module has no path to radar targets.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import replay
from scripts.fart_moisture import sequence_run as seq
from scripts.fart_storm import archive, reference, weather
from scripts.fart_unified import (
    atmosphere,
    choices,
    draft,
    native,
    origin,
    pack_native,
    region_fit,
    region_preds,
    satellite,
    trio_driver,
)

LOG = logging.getLogger(__name__)
TRIO_DRIVER = "c42f511b5bfe7dd107625c3148bab816d9dcaeda87cc68da16c25726067202db"
GROUPS = ("train", "extra", "fit", "triplets")
UNKNOWN = 255
CLEAR = 0


def encode(dbz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep exact 5/20/35 dBZ thresholds, quarter-dBZ bins and an unknown state."""
    if (
        dbz.shape != mask.shape
        or mask.dtype != bool
        or not np.isfinite(dbz[mask]).all()
    ):
        raise ValueError("Invalid forecast grid")
    y = np.where(
        mask, np.where(dbz >= 5, np.floor(dbz.clip(0, 63.5) * 4), CLEAR), UNKNOWN
    )
    return y.astype("u1")


def spin(site: str, t: int, flow: np.ndarray) -> np.ndarray:
    seed = int.from_bytes(
        hashlib.sha256(f"{site}:{t}:{seq.SEED}".encode()).digest()[:8], "little"
    )
    state = gen.AdvectedNoise(seed, seq.TILE, seq.TILE)
    old = seq.weather_wind(flow[0])
    fields = []
    for steps, actual in zip((3, 2, 1), flow[1:], strict=True):
        current = seq.weather_wind(actual)
        for i in range(1, steps + 1):
            seq.advect(state, old + (current - old) * (i / steps))
            if steps < 3:
                fields.append(state.field.copy())
        old = current
    return np.stack(fields)


def history(d: atmosphere.Driver, site: str, h: int) -> tuple:
    if not 15 <= h <= 60:
        raise ValueError("Expected two long-lead predecessors")
    area = native.geometry(site)
    f, c = area.image, area.air

    def init(g: env.Grid) -> np.ndarray:
        return g.begin(d.obs[None], d.t, d.times, d.surface, d.raw, d.air)

    image, coarse = init(f), init(c)

    def prepare(g: env.Grid, k: int, fine: bool = False) -> tuple:
        i = d.index(k)
        return g.prepare(
            image if g is f else coarse, d.t, k, d.surface[i], d.raw[i], d.air[i], fine
        )

    flow = np.stack(
        [col.flow(ep.pressure(c, prepare(c, h + int(j)))) for j in ep.OFFSETS]
    )
    random = spin(site, d.t, flow)
    prev = prepare(f, h - 3)[0]
    fields = []
    for k in (h - 2, h - 1, h):
        # The original first-frame pressure uses the ordinary station path.
        if k == h:
            prev = prepare(f, h - 1)[0]
        state = prepare(f, k, True)
        x = ep.fine(f, prev, state)
        if not np.array_equal(np.isfinite(x[..., 0]), f.mask):
            raise ValueError("Changed geography")
        x[~f.mask] = col.EMPTY
        fields.append(x.astype("f2"))
        prev = state[0]
    return np.stack(fields), random, f.mask.copy()


def driver(root: Path, group: str, t: int) -> atmosphere.Driver:
    if group == "triplets":
        return trio_driver.get(root, t, TRIO_DRIVER)
    if group == "train":
        return origin.get(root, t, native.LOOKBACK)
    return atmosphere.Driver.read(root, t, True)


def cases(root: Path, group: str) -> tuple:
    if group == "train":
        src = choices.Daily(root, "train", region_fit.PARENT)
        pairs = src.pairs
    elif group == "triplets":
        src = region_preds.Timing(root)
        pairs = src.inputs.rows
    elif group in ("extra", "fit"):
        src = region_preds.parents(root, group)
        roster = atmosphere.roster(root, group)
        pairs = {t: roster[t][::3] for t in src.issues}
    else:
        raise ValueError("Unsupported group")
    table = {t: [(str(s), int(h)) for s, h in pairs[t] if h >= 15] for t in src.issues}
    return src, {t: v for t, v in table.items() if v}


def setup() -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


@torch.inference_mode()
def work(root: Path, group: str, t: int, rows: list) -> tuple:
    d = driver(root, group, t)
    data = [history(d, s, h) for s, h in rows]
    return tuple(np.stack(v) for v in zip(*data, strict=True))


def control(src, group: str, t: int, rows: list) -> tuple:
    obj = src.get(t)
    x = obj if group == "train" else obj[0]
    step = 1 if group == "train" else 3
    ix = [j for j in range(0, len(x.h), step) if x.h[j] >= 15]
    if list(zip(x.s[ix], x.h[ix], strict=True)) != rows:
        raise ValueError("Different reference rows")
    return x.b[ix], x.mask[ix]


def check_first(
    root: Path, group: str, t: int, rows: list, src, wx: np.ndarray, noise: np.ndarray
) -> None:
    """Before drawing predecessors, require byte-identical first-frame inputs."""
    if group == "train":
        home = root / "unified" / "train" / "native"
        meta = archive.read(src.folder / "method.json", src.rec["method"])
        rec = archive.read(home / "receipt.json", meta["origin"])
        filename = home / f"{t}.npz"
        raw = (
            filename.read_bytes()
            if filename.is_file()
            else pack_native.unpack(filename.with_suffix(".npz.delta").read_bytes())
        )
        if hashlib.sha256(raw).hexdigest() != rec["files"][str(t)]:
            raise ValueError("Changed launch")
        path = BytesIO(raw)
    elif group == "triplets":
        path = src.inputs.folder / f"{t}.npz"
        if digest(path) != src.inputs.rec["files"][str(t)]:
            raise ValueError("Changed daily weather")
    else:
        info = src.parent.ref.info
        pin = satellite.PLANS[group]
        rec = archive.complete(root, info, pin, "weather", draft.WEATHER[group])
        path, _, _ = archive.check(root, info, pin, t, "weather", rec[str(t)])
    with np.load(path, allow_pickle=False) as z:
        ix = z["lead"] >= 15
        if list(zip(z["site"][ix], z["lead"][ix], strict=True)) != rows:
            raise ValueError("Changed first frame")
        for key, y in (("noise", noise), ("weather", wx)):
            x = z[key][ix] if group == "train" else z[key][ix, 0]
            if (
                x.shape != y[:, 2].shape
                or x.dtype != y.dtype
                or x.tobytes() != y[:, 2].tobytes()
            ):
                raise ValueError(f"Unmatched {key} {t}")


def predecessors(
    model: replay.Generator, t: int, h: np.ndarray, wx: np.ndarray, noise: np.ndarray
) -> np.ndarray:
    ids = [(i, k) for i in range(len(h)) for k in range(2)]
    out = np.empty((len(h), 2, 128, 128), "f")
    for j in range(0, len(ids), reference.BATCH):
        positions = ids[j : j + reference.BATCH]
        channels, aux = zip(
            *(
                reference.context(wx[i, k].astype("f"), t, int(h[i]) - 2 + k)
                for i, k in positions
            ),
            strict=True,
        )
        z = model.apply(channels, aux, [noise[i, k] for i, k in positions])
        for (i, k), field in zip(positions, z, strict=True):
            out[i, k] = field
    return out


def home(root: Path, group: str) -> Path:
    if group not in GROUPS:
        raise ValueError("Unknown calendar")
    return root / "unified" / "prior-echo" / group


def policy(group: str) -> dict:
    return {
        "group": group,
        "control": region_fit.PARENT
        if group == "train"
        else region_preds.policy(group)["parent"],
        "trio_driver": TRIO_DRIVER,
        "lookback": native.LOOKBACK,
        "code": digest(Path(__file__)),
        "source": {
            m.__name__: digest(Path(m.__file__))
            for m in (atmosphere, origin, seq, ep, reference, gen, native, replay)
        },
        "lags": [-2, -1],
        "floor_bins": 0.25,
    }


def validate(z, t: int, sig: str, rows: list, mask: np.ndarray) -> np.ndarray:
    previous = z["prior"]
    if (
        int(z["issue"]) != t
        or str(z["method"]) != sig
        or list(zip(z["site"], z["lead"], strict=True)) != rows
        or previous.shape != (len(rows), 2, 128, 128)
        or previous.dtype != np.uint8
        or np.any((previous != UNKNOWN) != mask[:, None])
    ):
        raise ValueError("Unpaired prior forecast")
    return previous


def run(root: Path, group: str, workers: int, trial: bool = False) -> None:
    setup()
    if (
        not torch.backends.mps.is_available()
        or digest(Path(gen.__file__)) != weather.GEN
    ):
        raise RuntimeError("Frozen generator required")
    src, table = cases(root, group)
    folder = home(root, group)
    folder.mkdir(exist_ok=True, parents=True)
    sig = freeze(folder / "method.json", policy(group)) if not trial else ""
    todo = list(table)[:3] if trial else list(table)
    model = replay.Generator("mps")
    files = {}
    frames = 0
    start = time.monotonic()
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        queue = deque()

        def submit(j: int) -> None:
            if j >= len(todo):
                return
            t = todo[j]
            path = folder / f"{t}.npz"
            job = (
                None
                if path.exists() and not trial
                else pool.submit(work, root, group, t, table[t])
            )
            queue.append((t, path, job))

        depth = workers + 1
        for i in range(depth):
            submit(i)
        for j in range(len(todo)):
            t, path, job = queue.popleft()
            rows = table[t]
            if shutil.disk_usage(root).free < 24 * 2**30:
                raise RuntimeError("Research reserve")
            _, valid = control(src, group, t, rows)
            if job is not None:
                wx, noise, mask = job.result()
                submit(j + depth)
                if not np.array_equal(mask, valid):
                    raise ValueError("Different geography")
                h = np.array([k for _, k in rows])
                check_first(root, group, t, rows, src, wx, noise)
                fields = predecessors(model, t, h, wx, noise)
                previous = encode(fields, np.broadcast_to(mask[:, None], fields.shape))
                if not trial:
                    with path.with_suffix(".part").open("wb") as f:
                        np.savez_compressed(
                            f,
                            issue=t,
                            site=np.array([s for s, _ in rows]),
                            lead=h,
                            method=sig,
                            prior=previous,
                        )
                    path.with_suffix(".part").replace(path)
            else:
                submit(j + depth)
            if not trial:
                with np.load(path, allow_pickle=False) as z:
                    validate(z, t, sig, rows, valid)
                files[str(t)] = digest(path)
            frames += len(rows)
            if j in (0, 9, len(todo) - 1) or (j + 1) % 100 == 0:
                LOG.info(
                    "Prior %s %d/%d %d cases, identical control inputs, %.1fs",
                    group,
                    j + 1,
                    len(todo),
                    frames,
                    time.monotonic() - start,
                )
    if not trial:
        LOG.info(
            "Prior %s %s",
            group,
            freeze(
                folder / "receipt.json",
                {"files": files, "method": sig, "frames": frames},
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    ap.add_argument("--trial", action="store_true")
    a = ap.parse_args()
    run(a.root, a.group, a.workers, a.trial)
