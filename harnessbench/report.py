"""Pass rates with 95% intervals, token cost per solved task, and paired comparisons with the base harness."""

from __future__ import annotations

import math
from collections import defaultdict


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar test: b pairs only the base solved, c only the other harness solved."""
    n = b + c
    if n == 0:
        return 1.0
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n), 6)


def summarize(records: list[dict], baseline: str = "base") -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by[r["system"]].append(r)
    out: dict = {"systems": {}}
    for name, rows in by.items():
        n = len(rows)
        solved = sum(r["correct"] for r in rows)
        tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
        out["systems"][name] = {
            "runs": n, "errors": sum(bool(r.get("error")) for r in rows),
            "pass": round(solved / n, 4) if n else None, "pass_ci95": list(wilson(solved, n)),
            "visible_pass": round(sum(r["visible_ok"] for r in rows) / n, 4) if n else None,
            "calls_per_task": round(sum(r["calls"] for r in rows) / n, 2) if n else None,
            "tokens_per_task": round(tokens / n) if n else None,
            "tokens_per_solved": round(tokens / solved) if solved else None,
        }
    base = {(r["question_id"], r["run"]): r["correct"] for r in by.get(baseline, [])}
    if base:
        out["vs_" + baseline] = {}
        for name, rows in by.items():
            if name == baseline:
                continue
            pairs = [(base[(r["question_id"], r["run"])], r["correct"]) for r in rows
                     if (r["question_id"], r["run"]) in base]
            b = sum(x and not y for x, y in pairs)
            c = sum(y and not x for x, y in pairs)
            out["vs_" + baseline][name] = {"pairs": len(pairs), "only_base": b, "only_this": c,
                                           "diff": round((c - b) / len(pairs), 4) if pairs else None,
                                           "p_value": mcnemar(b, c)}
    return out


def table(summary: dict, baseline: str = "base") -> str:
    vs = summary.get("vs_" + baseline, {})
    header = ("| Harness | Solved: all tests pass (95% CI) | vs base | Model calls per task | Tokens per task | "
              "Tokens per solved task |")
    lines = [header, "|---|---|---|---|---|---|"]
    for name, s in summary["systems"].items():
        d = vs.get(name)
        delta = "–" if d is None else f"{100 * d['diff']:+.1f} pts (p={d['p_value']:.3g})"
        per_solved = "–" if s["tokens_per_solved"] is None else f"{s['tokens_per_solved']:,}"
        lo, hi = s["pass_ci95"]
        lines.append(f"| {name} | {100 * s['pass']:.1f}% [{100 * lo:.1f}–{100 * hi:.1f}] | {delta} | "
                     f"{s['calls_per_task']} | {s['tokens_per_task']:,} | {per_solved} |")
    return "\n".join(lines)
