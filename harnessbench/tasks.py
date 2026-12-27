"""Coding tasks: a description, assert tests (the first is shown to the model; a solution must pass all of them),
optional setup."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    tests: list[str]
    setup: str = ""


def load_tasks(path: str | Path) -> list[Task]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Task(str(d["id"]), d["prompt"], list(d["tests"]), d.get("setup", "")))
    return out


def mbpp_tasks(split: str = "test") -> list[Task]:
    """MBPP sanitized (Austin et al., 2021). Needs the `datasets` package and network access."""
    from datasets import load_dataset

    rows = load_dataset("google-research-datasets/mbpp", "sanitized", split=split)
    return [Task(f"mbpp-{r['task_id']}", r["prompt"], list(r["test_list"]),
                 "\n".join(r.get("test_imports") or [])) for r in rows]


def save_tasks(tasks: list[Task], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps({"id": t.id, "prompt": t.prompt, "tests": t.tests, "setup": t.setup})
                                  + "\n" for t in tasks))
