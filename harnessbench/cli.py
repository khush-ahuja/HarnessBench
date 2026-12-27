"""harnessbench tasks | run | report"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .harness import CONFIGS, OpenAIChat, run_all
from .report import summarize, table
from .tasks import load_tasks, mbpp_tasks, save_tasks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="harnessbench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tasks", help="write MBPP sanitized tasks to a JSONL file (needs `datasets`)")
    t.add_argument("--out", default="tasks.jsonl")

    r = sub.add_parser("run", help="run every task under each harness")
    r.add_argument("tasks")
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    r.add_argument("--api-key-env", default="OPENAI_API_KEY",
                   help="name of the environment variable holding the key (never the key itself)")
    r.add_argument("--harnesses", default=",".join(CONFIGS))
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--out", default="results")

    s = sub.add_parser("report", help="summarize records JSONL files, one table per model")
    s.add_argument("files", nargs="+")
    s.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    if a.cmd == "tasks":
        tasks = mbpp_tasks()
        save_tasks(tasks, a.out)
        print(f"{len(tasks)} tasks -> {a.out}")
        return 0
    if a.cmd == "report":
        records = [json.loads(x) for f in a.files for x in Path(f).read_text().splitlines() if x.strip()]
        models = sorted({r.get("model", "") for r in records})
        sums = {m: summarize([r for r in records if r.get("model", "") == m]) for m in models}
        if a.json:
            print(json.dumps(sums if len(models) > 1 else sums[models[0]], indent=1))
        else:
            print("\n\n".join((f"### {m}\n\n" if m else "") + table(x) for m, x in sums.items()))
        return 0

    names = [n.strip() for n in a.harnesses.split(",") if n.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        print(f"unknown harness(es): {', '.join(unknown)}; choose from {', '.join(CONFIGS)}", file=sys.stderr)
        return 2
    tasks = load_tasks(a.tasks)
    if a.limit:
        tasks = tasks[: a.limit]
    chat = OpenAIChat(a.base_url, a.model, os.environ.get(a.api_key_env, "none"))
    records = [x | {"model": a.model} for x in run_all(chat, tasks, [CONFIGS[n] for n in names], a.runs, a.workers,
                                                      a.temperature)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.model.split("/")[-1]
    (out / f"records_{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    summary = summarize(records) | {"model": a.model, "runs": a.runs, "tasks": len(tasks),
                                    "temperature": a.temperature}
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    print(table(summary))
    errors = sum(bool(x["error"]) for x in records)
    if errors:
        print(f"\n{errors} of {len(records)} runs failed; see 'error' in the records", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
