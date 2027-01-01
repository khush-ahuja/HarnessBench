# Qwen2.5-Coder-1.5B-Instruct, MBPP sanitized test (257 tasks), 3 runs, T4

| Harness | Solved: all tests pass (95% CI) | vs base | Model calls per task | Tokens per task | Tokens per solved task |
|---|---|---|---|---|---|
| base | 63.7% [60.2–67.0] | – | 1.0 | 146 | 229 |
| plan | 47.2% [43.7–50.7] | -16.5 pts (p<1e-6) | 2.0 | 812 | 1,720 |
| review | 60.7% [57.2–64.1] | -3.0 pts (p=6.6e-05) | 2.0 | 459 | 757 |
| run3 | 65.8% [62.3–69.0] | +2.1 pts (p=3.1e-05) | 1.62 | 461 | 701 |
| run3+plan | 54.7% [51.2–58.2] | -8.9 pts (p=2e-06) | 2.86 | 1,661 | 3,034 |
| run3+review | 64.6% [61.2–67.9] | +0.9 pts (p=0.337) | 2.66 | 988 | 1,529 |
| all | 54.6% [51.1–58.1] | -9.1 pts (p=2e-06) | 3.84 | 2,533 | 4,639 |
