# 20261112-integrate-students — a distilled student of track B replaces M4

- **Date / author:** 2026-11-11 (written before any student artifact exists), José Carlos Riego. PLAN_V2 OT-7 for the students of PLAN_ALT (OB-2 S0, OB-3 S1).
- **Hypothesis:** a student distilled from the convolutional teacher (dev: teacher Q 0.578 vs 0.354,
  AUC 6v7 0.82) beats the delivered M4 on the Score.
  - **S0:** same specification (53 features) and kernel as M4, new weights → same latency.
  - **S1:** M4's specification + `conv_relu_mean` ops → more compute and memory per call.
- **Evaluation (fixed now; all on the Mac M3, same machine and data hash e80d63bc as M4's run):**
  1. Load the artifact with `tsclf.inference.load.build_kernel` (a `baselines/alt_<s>/model.py`
     wrapper); check: features_hash, W1/W2 float32-exact, robustness battery, no numba signature
     added after setup, setup time.
  2. Register on `val_shifted` + `test_demo` once (`evaluate.py --final --register
     20261112-student-<s>`).
  3. Quality: paired bootstrap of the Q-alone Δ vs `20261111-v2-minirocket-b` (same latency), CI95.
- **Decision rules (fixed now):**
  - **S0:** ADOPT if the Q-alone CI95 vs M4 excludes 0 (lower end > 0) and the test_demo veto does not
    fire. No Colab A/B: same predict path and arithmetic shape as M4.
  - **S1:** only if its Q-alone CI95 vs M4 excludes 0. Then a Colab A/B with
    `notebooks/colab_eval.ipynb` (harness on `val`, M4 vs S1, same session, 5 rounds, rotating
    order): ADOPT if the mean per-round latency ratio S1/M4 ≤ (Q_low)², with Q_low the lower end of
    the CI95 of S1's Q ratio vs M4 (break-even at the pessimistic quality). In-process benches do
    not replace this A/B.
  - If both pass, the one with the higher expected Score (Q ratio × latency ratio^-1/2) is adopted.
  - **test_demo veto:** any a_k below 0.30, or Q-alone Δ vs M4 below −10 %.
- **Handover (COORDINATION §5):** these rules implement criteria 1-3 for track B; deadline 12-nov
  12:00, after which `m4-deliverable` is delivered.
- **Time budget:** ≈ 30 min per student once the artifact arrives (+ one Colab run for S1).

## Result (filled after the run)
- **Not run: no student reached the handover.** Track B's dev screen (selection in dev, COORDINATION §2)
  rejected every student: S0 180.5, S1_2 169.9, CS4_2 194.4, warm-started S0w 195.6 (`baselines/alt_students/
  selected.json`: `beats_reference: false`) vs M4 206.2 (`experiments/prereg/20261111-alt-students.md`). The
  gate (`scripts/student_gate.py`, `baselines/alt_s0`, `baselines/alt_s1`) is on main; `check s0` / `check s1`
  passed on the first real artifacts (dry run). No val_shifted or test_demo look was spent. M4 stays.

