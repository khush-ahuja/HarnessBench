import json

import pytest

from harnessbench.cli import main
from harnessbench.harness import CONFIGS, extract_code, fenced_code, run_all, solve
from harnessbench.report import mcnemar, summarize, table, wilson
from harnessbench.sandbox import run_tests
from harnessbench.tasks import Task, load_tasks, save_tasks

ADD = Task("add", "Write a function add(a, b) that returns a + b.",
           ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(0, 0) == 0"])
ABS = Task("absdiff", "Write absdiff(a, b) returning the absolute difference.",
           ["assert absdiff(5, 3) == 2", "assert absdiff(3, 5) == 2"])

GOOD = {"add": "def add(a, b):\n    return a + b", "absdiff": "def absdiff(a, b):\n    return abs(a - b)"}
# wrong on the example test, so only a harness that runs it and retries can recover
FIRST_TRY = {"add": "def add(a, b):\n    return a - b", "absdiff": "def absdiff(a, b):\n    return b - a"}
# passes the example but not the hidden tests: no harness should get credit for it
OVERFIT = {"absdiff": "def absdiff(a, b):\n    return a - b"}


def fake(first=FIRST_TRY, usage=(10, 5)):
    """Answers with `first` on the first code request and the correct code once told about a failure."""
    def chat(messages, temperature, seed):
        last = messages[-1]["content"]
        name = next(k for k in GOOD if k in messages[1]["content"])
        if "plan" in last and "No code yet" in last:
            return "1. Do it.", *usage
        code = GOOD[name] if "failed" in last else first.get(name, GOOD[name])
        return f"```python\n{code}\n```", *usage
    return chat


def test_sandbox_passes_fails_and_times_out():
    assert run_tests(GOOD["add"], ADD.tests) == (True, "")
    ok, err = run_tests(FIRST_TRY["add"], ADD.tests)
    assert not ok and "AssertionError" in err
    ok, err = run_tests("while True: pass", [], timeout=1)
    assert not ok and "Timed out" in err
    ok, err = run_tests("import os\nassert 'HOME' not in os.environ", [])
    assert ok  # only PATH reaches the child process


def test_extract_code_takes_the_longest_block():
    assert extract_code("x\n```python\na=1\n```\n```py\nlonger = 2\n```") == "longer = 2"
    assert extract_code("def f(): pass") == "def f(): pass"


def test_retrying_on_the_example_test_recovers_and_is_counted():
    base = solve(fake(), ADD, CONFIGS["base"], 0)
    run3 = solve(fake(), ADD, CONFIGS["run3"], 0)
    assert not base["correct"] and base["calls"] == 1 and base["submissions"] == 1
    assert run3["correct"] and run3["calls"] == 2 and run3["submissions"] == 2
    assert run3["prompt_tokens"] == 20 and run3["completion_tokens"] == 10


def test_hidden_tests_decide_not_the_example():
    r = solve(fake(first=OVERFIT), Task("absdiff", ABS.prompt, ["assert absdiff(5, 3) == 2",
                                                                "assert absdiff(3, 5) == 2"]), CONFIGS["run3"], 0)
    assert r["visible_ok"] and not r["correct"] and r["submissions"] == 1


def test_plan_and_review_add_calls():
    assert solve(fake(), ADD, CONFIGS["plan"], 0)["calls"] == 2
    assert solve(fake(), ADD, CONFIGS["review"], 0)["calls"] == 2
    assert solve(fake(), ADD, CONFIGS["all"], 0)["calls"] == 4  # plan, code, review, one retry


def test_failed_requests_are_recorded():
    def broken(*a):
        raise ConnectionError("down")
    r = solve(broken, ADD, CONFIGS["base"], 0)
    assert "down" in r["error"] and not r["correct"]


def test_report():
    assert wilson(0, 0) == (0.0, 0.0)
    assert mcnemar(0, 0) == 1.0 and mcnemar(0, 12) < 0.001
    recs = run_all(fake(), [ADD, ABS], [CONFIGS["base"], CONFIGS["run3"]], runs=3, workers=4)
    s = summarize(recs)
    assert s["systems"]["base"]["pass"] == 0.0 and s["systems"]["run3"]["pass"] == 1.0
    assert s["vs_base"]["run3"]["only_this"] == 6 and s["vs_base"]["run3"]["diff"] == 1.0
    assert s["systems"]["run3"]["tokens_per_solved"] == 30
    assert s["systems"]["base"]["tokens_per_solved"] is None
    text = table(s)
    assert "| run3 | 100.0%" in text and "Solved" in text and "+100.0 pts" in text


def test_tasks_round_trip_and_cli(tmp_path, capsys):
    f = tmp_path / "t.jsonl"
    save_tasks([ADD, ABS], f)
    assert load_tasks(f) == [ADD, ABS]
    recs = run_all(fake(), [ADD], [CONFIGS["base"]], runs=1, workers=1)
    rf = tmp_path / "r.jsonl"
    rf.write_text("".join(json.dumps(r | {"model": m}) + "\n" for m in ("a", "b") for r in recs))
    assert main(["report", str(rf)]) == 0
    out = capsys.readouterr().out
    assert "### a" in out and "### b" in out
    assert main(["run", str(f), "--model", "m", "--harnesses", "nope"]) == 2


def test_http_client_reads_usage(monkeypatch):
    import httpx

    from harnessbench.harness import OpenAIChat

    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}],
                                         "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    monkeypatch.setattr("harnessbench.harness.time.sleep", lambda s: None)
    chat = OpenAIChat("http://x/v1", "m")
    chat.client = httpx.Client(transport=httpx.MockTransport(handler))
    assert chat([{"role": "user", "content": "q"}], 0.7, 1) == ("hi", 7, 3)
    assert len(calls) == 2 and calls[-1]["seed"] == 1


@pytest.mark.parametrize("name", list(CONFIGS))
def test_every_harness_solves_with_a_correct_model(name):
    r = solve(fake(first=GOOD), ADD, CONFIGS[name], 0)
    assert r["correct"] and not r["error"]


def test_fenced_code_is_empty_without_a_block():
    assert fenced_code("The code is already correct.") == ""
    assert fenced_code("ok\n```python\nx = 1\n```") == "x = 1"


def test_review_reply_without_code_keeps_the_first_answer():
    from harnessbench.tasks import Task
    task = Task(id="t1", prompt="Write add(a, b).", tests=["assert add(1, 2) == 3"], setup="")
    replies = iter(["```python\ndef add(a, b):\n    return a + b\n```", "The code is already correct."])
    rec = solve(lambda m, t, s: (next(replies), 1, 1), task, CONFIGS["review"], 0)
    assert rec["correct"] and rec["unfenced_followups"] == 1
