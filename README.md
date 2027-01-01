# HarnessBench

[![tests](https://github.com/khush-ahuja/HarnessBench/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/HarnessBench/actions/workflows/tests.yml)

The harness is everything around the model in an agent: the prompts, the tools, the loop that decides what happens next. HarnessBench keeps the model fixed and asks **what each part of a coding-agent harness adds in solved tasks, and what it costs in model calls and tokens.**

## Results

Qwen2.5-Coder-1.5B-Instruct on one T4, all 257 MBPP sanitized test tasks, 3 runs each (771 attempts per harness). `vs base` is the paired change on the same task and run, with an exact McNemar p-value.

| Harness | Solved: all tests pass (95% CI) | vs base | Model calls per task | Tokens per task | Tokens per solved task |
|---|---|---|---|---|---|
| base | 63.7% [60.2–67.0] | – | 1.0 | 146 | 229 |
| plan | 47.2% [43.7–50.7] | -16.5 pts (p<1e-6) | 2.0 | 812 | 1,720 |
| review | 60.7% [57.2–64.1] | -3.0 pts (p=6.6e-05) | 2.0 | 459 | 757 |
| run3 | 65.8% [62.3–69.0] | +2.1 pts (p=3.1e-05) | 1.62 | 461 | 701 |
| run3+plan | 54.7% [51.2–58.2] | -8.9 pts (p=2e-06) | 2.86 | 1,661 | 3,034 |
| run3+review | 64.6% [61.2–67.9] | +0.9 pts (p=0.337) | 2.66 | 988 | 1,529 |
| all | 54.6% [51.1–58.1] | -9.1 pts (p=2e-06) | 3.84 | 2,533 | 4,639 |

- **Only run-and-retry pays for itself.** It is the one part that solves more tasks (+2.1 points), at 3.1× the tokens per solved task.
- **Planning first hurts this model.** It solves 16.5 points fewer tasks and costs 7.5× the tokens per solved task.
- **Self-review without running anything does not help.** Alone it loses 3.0 points; on top of run-and-retry it adds nothing measurable.
- **Stacking everything is the worst value.** `all` solves 9.1 points fewer than `base` at 20× the tokens per solved task.
- **A harness bug can look like a finding.** A first run scored `review` at 22.4%: when a review reply had no code block, the harness graded the prose as code. Fixed in [a6cad23](https://github.com/khush-ahuja/HarnessBench/commit/a6cad23) with a test; the table above is after the fix. The record now counts such replies (`unfenced_followups`).

The 7B model has not been run yet. Table: [`results/coder-1.5b.md`](results/coder-1.5b.md).

## Harnesses

| Harness | Plan first | Self-review | Run the example test and retry |
|---|---|---|---|
| `base` | | | |
| `plan` | yes | | |
| `review` | | yes | |
| `run3` | | | up to 3 submissions |
| `run3+plan` | yes | | up to 3 submissions |
| `run3+review` | | yes | up to 3 submissions |
| `all` | yes | yes | up to 3 submissions |

- **Plan first:** the model writes a short numbered plan, including edge cases, then codes from it.
- **Self-review:** the model rereads the task and its code and returns a corrected version, without running anything.
- **Run and retry:** the code runs against the one test shown in the task; on failure the error goes back to the model, which tries again.

## How it is measured

- **Tasks:** MBPP sanitized test split ([Austin et al., 2021](https://arxiv.org/abs/2108.07732)), 257 short Python functions. The model sees the description and the first assert; a task counts as solved only if the final code passes every assert, the standard MBPP pass@1.
- **Isolation:** each program runs in its own `python -I` process, in an empty temporary folder, with only `PATH` in its environment and a 10-second limit.
- **Repeats:** three runs per harness at temperature 0.7, so a difference has to beat run-to-run noise.
- **Reported per harness:** share solved with a 95% Wilson interval, the change against `base` on the same task and run with an exact McNemar test, model calls per task, tokens per task, and **tokens per solved task**, which is what a team actually pays.

## Run it

```bash
pip install -e ".[bench]"
harnessbench tasks --out tasks.jsonl
vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct
harnessbench run tasks.jsonl --model Qwen/Qwen2.5-Coder-1.5B-Instruct --runs 3
harnessbench report results/records_*.jsonl
```

Any OpenAI-compatible endpoint works. For a hosted one, put the key in an environment variable and pass its name: `--api-key-env GROQ_API_KEY`. [`bench/colab.ipynb`](bench/colab.ipynb) runs the full benchmark on a GPU.

## Tests

18 CPU tests with a scripted model: the sandbox passes, fails, times out and hides the environment; run-and-retry recovers from a failed example and its extra calls and tokens are counted; code that passes the shown test but fails the rest gets no credit; plan and review add exactly one call each; a review reply with no code block keeps the previous code; failed requests are recorded; the report's intervals, paired test and tokens per solved task are right; the HTTP client reads token usage and retries on 503.

```bash
pip install -e ".[dev]" && pytest
```

## Limitations

- Short single-function tasks. Gains from planning may only show on longer, multi-file work.
- One shown test per task, so run-and-retry gets one signal; a harness with more tests to run would do better.
- Small open models at temperature 0.7. A stronger model may need less help from the harness.

## License

MIT
