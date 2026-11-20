---
name: experiment
description: Runs a complete, traceable experiment on a hypothesis (pre-registration, branch, minimal implementation, evaluation, adversarial review, decision and record). Invoke with /experiment <one-sentence hypothesis>.
argument-hint: "[one-sentence hypothesis]"
disable-model-invocation: true
---

# /experiment $ARGUMENTS

Goal: decide with evidence whether the hypothesis improves score_hat. A well-documented negative experiment is a
valid result; an experiment without pre-registration is not.

1. **Context.** Read `EXPERIMENTS.md`, `experiments/leaderboard.md` and the recent preregs. If the hypothesis was
   already tested, say so and stop.
2. **Pre-registration** in `experiments/prereg/<id>.md` (id = `YYYYMMDD-<slug>`): hypothesis, physical/statistical
   mechanism, minimal change, expected Δscore_hat, expected Δlatency (µs) and its effect via the √ law, success
   criterion (paired CI95 of Δscore_hat > 0), time budget. If the budget exceeds 2 h, ask for confirmation.
3. **Prior evidence (optional).** If the technique is new to the repo, delegate to `sota-researcher` with a
   concrete question and a 30-min time-box.
4. **Branch.** `git switch -c exp/<id>` from an up-to-date `main`.
5. **Minimal implementation** behind a flag in `configs/`, with tests (`fast`) and, if it touches inference, a
   reference implementation + parity test.
6. **Evaluation.** Delegate to `eval-runner` (new model and current best, same seeds and splits).
7. **Review.** Delegate to `critic`, passing it the diff, the prereg and the run. Address every BLOCKER/MAJOR or
   document why it does not apply. At most 2 fix iterations; if it does not converge, close as inconclusive.
8. **Decision** in the prereg: ADOPT (open a PR to main), REJECT (close the branch, keep the prereg and the run) or
   ITERATE (new hypothesis, new id). Add a line to `EXPERIMENTS.md`: id | hypothesis | result | latency effect | decision.
9. **PR** (if adopted): Conventional Commits title; body with the prereg, the results table and the critic's
   verdict. The PR includes the `EXPERIMENTS.md` line.
