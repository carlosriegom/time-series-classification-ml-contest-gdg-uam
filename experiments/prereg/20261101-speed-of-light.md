# 20261101-speed-of-light — harness overhead with a do-nothing model

- **Date / author:** 2026-11-01, José Carlos Riego
- **Question:** how many samples per run can the harness deliver, and which cap binds first for a
  microsecond model: 60 s of predict time, 10 M samples, or 30 min of wall clock?
- **Setup:** placeholder `model.py` (returns a constant) through the official harness.
  1. `--source file:data/val.npz --set time_budget_s=20` (20 006 rows; expected end: `stream_exhausted`).
  2. Same on `data/train_100k.npz` (100 000 rows) for a steadier per-sample overhead.
- **Quantities:** n_scored, scored_wall_time_s, end_reason, mean predict latency.
  Overhead per sample $o$ = scored_wall_time_s / n_scored. Extrapolation:
  $N(\bar t)=\min\big(60/\bar t,\ 10^7,\ 1800/(o+\bar t)\big)$.
- **Expected:** $o$ of tens of µs (IPC through a pipe + producer queues), so the 30 min wall clock binds before
  10 M samples for any model faster than ≈ $1800/10^7 - o$.
- **Caveats:** local machine (Apple silicon), file producer instead of the official generator; must be repeated
  in Colab (notebooks/colab_eval.ipynb).

## Result
- Run: `experiments/runs/20261101-speed-of-light.json`, summary in `experiments/speed_of_light.json`.
- Overhead 40.2 µs/sample locally (100k rows; 11.8 µs of it waiting for the producers), placeholder predict 0.10 µs.
- For t̄ < 6 µs the 10 M sample cap binds (≈ 7 min of wall clock per run); the 30 min wall clock would only bind
  if the overhead exceeded 180 µs/sample. Decision: reference; repeat in Colab.
