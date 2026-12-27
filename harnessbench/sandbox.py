"""Run model-written code against assert tests in a separate, isolated Python process."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def run_tests(code: str, tests: list[str], setup: str = "", timeout: float = 10.0) -> tuple[bool, str]:
    """Returns (all passed, error text). Runs `python -I` in an empty temp dir with only PATH in the environment."""
    program = "\n".join([setup, code, "", *tests, ""])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=timeout,
                               check=False, env={"PATH": os.environ.get("PATH", "")})
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {timeout:.0f} s."
    if p.returncode == 0:
        return True, ""
    err = (p.stderr or p.stdout or "").strip().splitlines()
    return False, "\n".join(err[-12:]) or f"exit code {p.returncode}"
