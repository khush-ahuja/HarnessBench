"""A coding agent whose harness parts can be switched on one at a time: a plan before coding, a self-review
before submitting, and a loop that runs the example test and feeds the error back."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx

from .sandbox import run_tests
from .tasks import Task

SYSTEM = ("You are a careful Python programmer. Reply with one complete Python code block that defines the requested "
          "function. No explanations outside the code block.")


@dataclass(frozen=True)
class Config:
    name: str
    plan: bool = False  # write a short plan first, then code from it
    review: bool = False  # reread the code against the task and fix it once, without running it
    attempts: int = 1  # >1: run the example test and retry with its error, up to this many submissions


CONFIGS = {c.name: c for c in [
    Config("base"),
    Config("plan", plan=True),
    Config("review", review=True),
    Config("run3", attempts=3),
    Config("run3+plan", plan=True, attempts=3),
    Config("run3+review", review=True, attempts=3),
    Config("all", plan=True, review=True, attempts=3),
]}


class OpenAIChat:
    """Returns (text, prompt_tokens, completion_tokens)."""

    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: float = 180.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def __call__(self, messages: list[dict], temperature: float, seed: int) -> tuple[str, int, int]:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "seed": seed,
                "max_tokens": 700}
        for attempt in range(5):
            r = self.client.post(self.url, json=body)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage") or {}
            return (data["choices"][0]["message"].get("content") or "", usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0))
        r.raise_for_status()
        return "", 0, 0


Chat = Callable[[list[dict], float, int], tuple[str, int, int]]

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    blocks = FENCE.findall(text or "")
    return max(blocks, key=len).strip() if blocks else (text or "").strip()


def fenced_code(text: str) -> str:
    """The longest fenced block, or "" when the reply has none (e.g. "The code is already correct.")."""
    blocks = FENCE.findall(text or "")
    return max(blocks, key=len).strip() if blocks else ""


def task_prompt(task: Task) -> str:
    return f"{task.prompt}\n\nYour code must pass this test:\n{task.tests[0]}"


def solve(chat: Chat, task: Task, cfg: Config, run: int, temperature: float = 0.7) -> dict:
    """One attempt at one task under one harness. Returns an EvalGate-style record."""
    used = {"prompt": 0, "completion": 0, "calls": 0, "unfenced": 0}

    def ask(messages: list[dict]) -> str:
        text, p, c = chat(messages, temperature, run * 100 + used["calls"])
        used["prompt"] += p
        used["completion"] += c
        used["calls"] += 1
        return text

    messages = [{"role": "system", "content": SYSTEM}]
    error = ""
    try:
        if cfg.plan:
            plan = ask(messages + [{"role": "user", "content": task_prompt(task) + "\n\nFirst write a short numbered "
                                    "plan (at most 5 steps) for the function, including edge cases. No code yet."}])
            messages += [{"role": "user", "content": task_prompt(task) + "\n\nFirst write a short plan."},
                         {"role": "assistant", "content": plan},
                         {"role": "user", "content": "Now write the code following your plan."}]
        else:
            messages.append({"role": "user", "content": task_prompt(task)})
        reply = ask(messages)
        messages.append({"role": "assistant", "content": reply})
        code = extract_code(reply)
        if cfg.review:
            messages.append({"role": "user", "content": "Reread the task and your code. Check the example test, edge "
                             "cases and the function name. Reply with the corrected complete code block (or the same "
                             "code if it is already right)."})
            reply = ask(messages)
            messages.append({"role": "assistant", "content": reply})
            new = fenced_code(reply)
            used["unfenced"] += not new
            code = new or code  # a reply without a code block keeps the previous code
        submissions = 1
        visible_ok, visible_err = run_tests(code, task.tests[:1], task.setup)
        while not visible_ok and submissions < cfg.attempts:
            messages.append({"role": "user", "content": f"Running the example test failed:\n{visible_err[-800:]}\n\n"
                             "Fix the code and reply with the complete corrected code block."})
            reply = ask(messages)
            messages.append({"role": "assistant", "content": reply})
            new = fenced_code(reply)
            used["unfenced"] += not new
            code = new or code
            submissions += 1
            visible_ok, visible_err = run_tests(code, task.tests[:1], task.setup)
        hidden_ok, _ = run_tests(code, task.tests, task.setup)  # scored on every test, as MBPP pass@1 is
    except Exception as e:  # noqa: BLE001 - a failed request is recorded, not hidden
        error = f"{type(e).__name__}: {e}"[:200]
        visible_ok = hidden_ok = False
        submissions = 0
    return {"system": cfg.name, "run": run, "question_id": task.id, "category": "all", "correct": bool(hidden_ok),
            "visible_ok": bool(visible_ok), "submissions": submissions, "calls": used["calls"],
            "prompt_tokens": used["prompt"], "completion_tokens": used["completion"],
            "unfenced_followups": used["unfenced"], "error": error}


def run_all(chat: Chat, tasks: list[Task], configs: list[Config], runs: int, workers: int = 16,
            temperature: float = 0.7) -> list[dict]:
    jobs = [(t, c, r) for r in range(runs) for c in configs for t in tasks]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda j: solve(chat, j[0], j[1], j[2], temperature), jobs))
