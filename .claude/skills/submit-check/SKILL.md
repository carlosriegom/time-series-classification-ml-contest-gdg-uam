---
name: submit-check
description: Simulates the submission exactly as the judges evaluate it (clean clone, clean environment with only requirements.txt, official harness) and audits the contract. Invoke with /submit-check before every candidate submission.
disable-model-invocation: true
---

# /submit-check

Run each item and report it as OK/FAIL with evidence:

1. Clean working tree and the commit on a pushed branch. Note the sha.
2. `git clone` the repo (from the remote URL if there is one, otherwise from the local path) into a temporary
   directory; `git lfs pull` if LFS is used. Check that `model.py` is at the root and that there are no files
   > 100 MB outside LFS.
3. A NEW virtual environment with Colab's Python version; install ONLY `requirements.txt`. Check that importing
   `model.py` does not pull in torch/sklearn/lightgbm/wandb/pandas (inspect `sys.modules` after the import).
4. Search the clone for absolute paths or dependencies on the working directory (`/home/`, `/Users/`, `C:\`).
5. From the root of the main repo:
   `python contest/harness.py evaluate --model <clone>/model.py --source file:data/test_demo.npz --runs 1`
   and another run with `--source file:data/val_shifted.npz --set time_budget_s=10`. Check in `results/`:
   setup_time_s (< 30 s desirable), warmup latency (no call > 0.5 s), n_exception = n_invalid = n_soft_timeout = 0.
6. Robustness: `pytest -m robustness` against the clone.
7. `requirements.txt` is compatible with the versions that `notebooks/colab_eval.ipynb` reports in Colab (lower
   bounds only, no exact pins: CLAUDE.md §5b).
8. README and `artifacts/current/MODEL_CARD.md` are up to date (results, Colab latency, sha).

Finish with the verdict READY / NOT READY and the instructions to run `notebooks/colab_eval.ipynb` in Colab on
this sha (a mandatory step before submitting).
