---
name: evaluate
description: Evaluates a model with the repo's official protocol (tests, score_hat with CI on val and val_shifted, test_demo as a final check, local and estimated Colab latency, harness smoke test) and registers the run. Invoke with /evaluate <model.py path or config> [run id].
argument-hint: "[model.py path or config] [id]"
context: fork
agent: eval-runner
background: false
---

Evaluate `$ARGUMENTS` following your fixed procedure exactly (steps 1–5).
If no id is given, use `YYYYMMDD-HHMM-<branch>`.
Compare against the best run in `experiments/leaderboard.md` with a paired bootstrap.
Return only the standard output table and, if something failed, the minimal reproduction.
