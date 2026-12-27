# HarnessBench

[![tests](https://github.com/khush-ahuja/HarnessBench/actions/workflows/tests.yml/badge.svg)](https://github.com/khush-ahuja/HarnessBench/actions/workflows/tests.yml)

The harness is everything around the model in an agent: the prompts, the tools, the loop that decides what happens next. HarnessBench keeps the model fixed and asks **what each part of a coding-agent harness adds in solved tasks, and what it costs in model calls and tokens.**

## Results

Being run: Qwen2.5-Coder at 1.5B and 7B on one T4, all 257 MBPP sanitized test tasks, 7 harnesses, 3 runs each. The numbers, including any part that costs tokens and solves nothing extra, will be published here.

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

16 CPU tests with a scripted model: the sandbox passes, fails, times out and hides the environment; run-and-retry recovers from a failed example and its extra calls and tokens are counted; code that passes the shown test but fails the rest gets no credit; plan and review add exactly one call each; failed requests are recorded; the report's intervals, paired test and tokens per solved task are right; the HTTP client reads token usage and retries on 503.

```bash
pip install -e ".[dev]" && pytest
```

## Limitations

- Short single-function tasks. Gains from planning may only show on longer, multi-file work.
- One shown test per task, so run-and-retry gets one signal; a harness with more tests to run would do better.
- Small open models at temperature 0.7. A stronger model may need less help from the harness.

## License

MIT
