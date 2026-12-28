"""One explicit, isolated GPT-6.3 Astra medium decision per observation briefing.

No tools, network in the workspace, previous messages, scores or verification
files. The only image and text are produced from the launch packet. Reuse
previously recorded answers on retries. Replaying answers costs no inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.fart_astra import runner as r
from scripts.fart_astra import schedule

MODEL = "gpt-6.3-astra"
EFFORT = "medium"
LOG = logging.getLogger(__name__)
OFF = (
    "apps",
    "plugins",
    "multi_agent_v2",
    "shell_tool",
    "unified_exec",
    "view_image",
    "image_generation",
)


def command(cli: Path, schema: Path, picture: Path, answer: Path) -> list[str]:
    return [
        str(cli),
        "exec",
        "--ignore-user-config",
        "--no-read-memories",
        "--no-subagents",
        *(x for flag in OFF for x in ("--disable", flag)),
        "--web-search",
        "disabled",
        "--ephemeral",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--effort",
        EFFORT,
        "-m",
        MODEL,
        "--json",
        "-c",
        'approval_policy="never"',
        "-c",
        'default_permissions="brief"',
        "-c",
        'permissions.brief.filesystem={":minimal"="read",'
        + json.dumps(str(cli.parent))
        + '="read",":workspace_roots"={"."="read"}}',
        "-c",
        "permissions.brief.network.enabled=false",
        "--output-schema",
        str(schema),
        "-i",
        str(picture),
        "-o",
        str(answer),
        "-",
    ]


def check_events(text: str) -> dict:
    usage = []
    messages = []
    for line in text.splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if kind in ("thread.started", "turn.started"):
            continue
        if kind == "turn.completed":
            usage.append(event["usage"])
        elif kind in ("item.started", "item.completed", "item.updated"):
            item = event["item"]
            if item["type"] not in ("agent_message", "reasoning"):
                raise ValueError(f"Unexpected tool or activity {item['type']}")
            if item["type"] == "agent_message" and kind == "item.completed":
                messages.append(item["text"])
        else:
            raise ValueError(f"Unexpected inference status {kind}")
    if len(usage) != 1 or len(messages) != 1:
        raise ValueError("Expected a single complete response")
    return {"usage": usage[0], "decision": json.loads(messages[0])}


def infer(schema: Path, picture: Path, text: str) -> dict:
    home = Path.home()
    binary = shutil.which("codex")
    if not binary:
        raise ValueError("Codex CLI missing")
    cli = Path(binary).resolve()
    with tempfile.TemporaryDirectory(prefix="wx-brief-", dir=home) as tmp:
        directory = Path(tmp)
        here = directory / "empty"
        here.mkdir()
        answer = directory / "output.json"
        env = {
            "HOME": str(home),
            "CODEX_HOME": str(home / ".codex"),
            "USER": os.environ["USER"],
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "TERM": "dumb",
            "TMPDIR": str(directory),
        }
        start = time.monotonic()
        proc = subprocess.run(
            command(cli, schema, picture, answer),
            cwd=here,
            env=env,
            text=True,
            input=text,
            capture_output=True,
            timeout=240,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(
                f"Operator exited {proc.returncode} {proc.stderr[-320:]} {proc.stdout[-240:]}"
            )
        result = check_events(proc.stdout)
        if list(here.iterdir()) or result["decision"] != json.loads(
            answer.read_bytes()
        ):
            raise ValueError("Inconsistent response")
        return {**result, "seconds": time.monotonic() - start}


def decide(root: Path, plan: dict, brief: dict, t: int) -> tuple:
    issue = plan["issues"][str(t)]
    case = root / plan["folder"] / r.stamp(t)
    path = root / "results/brief" / r.stamp(t)
    briefing = brief["records"][str(t)]
    record = r.read(path / "record.json", briefing)
    if (
        record["issue"] != t
        or record["spec"] != brief["schedule"]
        or record["receipt"] != issue["receipt"]
        or record["mode"] != "brief"
    ):
        raise ValueError("Wrong observation briefing")
    for name in ("brief.txt", "weather.png"):
        if r.sha(path / name) != record["files"][name]:
            raise ValueError("Changed briefing")
    module = r.engine(root)
    request = (
        (root / "engine/FORECAST.md").read_text()
        + "\n\n"
        + (path / "brief.txt").read_text()
    )
    dest = case / "decision.json"
    trace = {
        "program": r.SEAL,
        "issue": t,
        "receipt": issue["receipt"],
        "briefing": briefing,
        "model": MODEL,
        "effort": EFFORT,
        "operator": r.sha(Path(__file__)),
    }
    if dest.exists():
        answer = json.loads(dest.read_bytes())
        if any(answer.get(k) != v for k, v in trace.items()):
            raise ValueError("Changed response binding")
    else:
        answer = {
            **trace,
            **infer(root / "engine/schema.json", path / "weather.png", request),
        }
        module.validate(answer["decision"])
        r.save(dest, answer)
    zones = module.validate(answer["decision"])
    LOG.info("Decision %s, %d zones, %.2fs", case.name, len(zones), answer["seconds"])
    return str(t), r.sha(dest)


def request_all(root: Path, spec: str, pin: str, workers: int) -> str:
    plan = r.read(root / f"{spec}.json", spec)
    brief = r.read(root / "results/brief" / (plan["folder"] + ".json"), pin)
    if (
        plan["program"] != r.SEAL
        or brief["mode"] != "brief"
        or brief["schedule"] != spec
        or set(brief["records"]) != set(plan["issues"])
        or not 1 <= workers <= 2
    ):
        raise ValueError("Wrong decision plan")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = dict(
            pool.map(
                lambda t: decide(root, plan, brief, t), sorted(map(int, plan["issues"]))
            )
        )
    return schedule.signed(root, {"spec": spec, "brief": pin, "decisions": rows})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("spec")
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    LOG.info(
        "Operator decisions %s",
        request_all(args.root.resolve(), args.spec, args.pin, args.workers),
    )
