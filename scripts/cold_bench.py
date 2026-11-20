"""Warm vs cold-cache latency of ``predict`` (experiment 20261111-cold-latency).

    uv run python scripts/cold_bench.py model.py path/to/other/model.py [--pollute both]

The official harness worker blocks on a Pipe ``recv()`` between samples while the parent works
(~400 us per sample in Colab), so every timed ``predict`` starts with caches, TLB and branch
predictors polluted. This bench reproduces that in one process:

* ``warm``: back-to-back calls (what ``make bench`` measures);
* ``cold``: before each timed call, untimed pollution: ``data`` = a sweep over a buffer larger
  than the caches (``--evict-mb``), ``py`` = interpreted Python work like the harness's (pickle
  round trip, dict/list churn, small numpy ops), ``both`` = the two, ``code`` = the data sweep
  plus running ~hundreds of KB of distinct machine code (evicts the instruction cache, which a
  data sweep does not touch).

The ``Sample`` is built from bytes AFTER the pollution, as the harness does (``np.frombuffer`` on
the received bytes, read-only). Models are interleaved in rotated order within every repeat, so
load drift on a shared machine hits all of them alike; report the median of the per-repeat
means and their spread, and compare models only within one invocation.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from tsclf.modelio import load_model  # noqa: E402
from tsclf.paths import DATA, add_contest_to_path  # noqa: E402

add_contest_to_path()
from competition_api import Sample, load_dataset  # noqa: E402

_PC = time.perf_counter_ns


def code_evictor(n_kernels: int = 12):
    """``n_kernels`` distinct generated v2 feature kernels (~20 KB of machine code each, ~250 KB
    in all, more than the M3's 192 KB L1i): running them pushes the timed kernel's code out of
    the instruction cache, which a data sweep does not (separate L1i). Compiles in ~10-20 s."""
    from tsclf.features.v2 import AUX_SHAPE, make_features, v1_spec

    rng = np.random.default_rng(1)
    kernels = []
    for _ in range(n_kernels):
        spec = v1_spec()
        for p in spec:
            if p["op"] == "acf":
                p["lags"] = sorted(int(v) for v in rng.choice(np.arange(1, 64), 10, replace=False))
        kernels.append(make_features(spec)[0])
    x = rng.normal(size=(4, 256)).astype(np.float32)
    buf, dz, out = np.zeros((4, 256)), np.zeros(AUX_SHAPE), np.zeros(128)

    def run() -> None:
        for k in kernels:
            k(x, 1.0, buf, dz, out)

    run()
    return run


class Polluter:
    """Untimed work run before each cold call."""

    def __init__(self, mode: str, evict_mb: int = 48, seed: int = 0) -> None:
        self.mode = mode
        self.evict = (
            np.ones(evict_mb * 1024 * 1024 // 8) if mode in ("data", "both", "code") else None
        )
        self.code = code_evictor() if mode == "code" else None
        self.rng = np.random.default_rng(seed)
        self.junk = {f"k{i}": i for i in range(4000)}

    def __call__(self, raw: bytes, meta: dict) -> None:
        if self.evict is not None:
            np.add(self.evict, 1.0, out=self.evict)  # touches every line
        if self.code is not None:
            self.code()  # evicts the instruction cache too
        if self.mode in ("py", "both"):
            # harness-like interpreted work: generate, pickle/unpickle, bookkeeping
            x = self.rng.standard_normal((4, 256)).astype(np.float32)
            msg = pickle.loads(pickle.dumps(("predict", raw, (4, 256), dict(meta)), protocol=5))
            d = {k: v + 1 for k, v in self.junk.items() if v % 3}
            s = sorted(str(v) for v in list(d.values())[:1500])
            json.dumps({"m": msg[3], "s": s[:50], "x": float(x.sum())})


def load_raw(path: Path, n: int, seed: int = 0) -> list[tuple[bytes, dict]]:
    ds = load_dataset(path)
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return [(np.array(ds.series[j], dtype=np.float32).tobytes(), ds.meta_at(int(j))) for j in idx]


def time_block(model, raw, n: int, offset: int, pollute) -> np.ndarray:
    """``n`` timed calls; ``pollute`` (or None) runs untimed before building each Sample."""
    ts = np.empty(n)
    m = len(raw)
    for i in range(n):
        b, meta = raw[(offset + i) % m]
        if pollute is not None:
            pollute(b, meta)
        x = Sample(np.frombuffer(b, dtype=np.float32).reshape(4, 256), meta)
        t0 = _PC()
        model.predict(x)
        ts[i] = _PC() - t0
    return ts / 1e3


def interleaved(models: dict, raw, pollute, repeats: int, n: int, warm_n: int) -> dict:
    """{name: {"warm": [per-repeat means], "cold": [...]}} with the order rotated every repeat."""
    names = list(models)
    res = {k: {"warm": [], "cold": [], "warm_p50": [], "cold_p50": []} for k in names}
    for r in range(repeats):
        order = names[r % len(names) :] + names[: r % len(names)]
        for k in order:
            m = models[k]
            time_block(m, raw, warm_n, r * 7, None)  # re-warm after the previous model
            w = time_block(m, raw, n, r * n, None)
            c = time_block(m, raw, n, r * n, pollute)
            res[k]["warm"].append(float(w.mean()))
            res[k]["cold"].append(float(c.mean()))
            res[k]["warm_p50"].append(float(np.median(w)))
            res[k]["cold_p50"].append(float(np.median(c)))
    return res


def summarize(res: dict, ref: str | None = None) -> list[dict]:
    rows = []
    names = list(res)
    ref = ref or names[0]
    for k in names:
        w, c = np.array(res[k]["warm"]), np.array(res[k]["cold"])
        row = {
            "model": k,
            "warm_med": float(np.median(w)),
            "warm_min": float(w.min()),
            "warm_max": float(w.max()),
            "cold_med": float(np.median(c)),
            "cold_min": float(c.min()),
            "cold_max": float(c.max()),
            "penalty_med": float(np.median(c - w)),
            "warm_p50_med": float(np.median(res[k]["warm_p50"])),
            "cold_p50_med": float(np.median(res[k]["cold_p50"])),
            "cold_p50_diff_med": float(
                np.median(np.array(res[k]["cold_p50"]) - np.array(res[ref]["cold_p50"]))
            ),
        }
        # paired per-repeat ratio vs the reference (same repeat, adjacent in time)
        cr = np.array(res[ref]["cold"])
        wr = np.array(res[ref]["warm"])
        row["cold_ratio_med"] = float(np.median(c / cr))
        row["cold_diff_med"] = float(np.median(c - cr))
        row["cold_diff_min"] = float((c - cr).min())
        row["cold_diff_max"] = float((c - cr).max())
        row["warm_diff_med"] = float(np.median(w - wr))
        rows.append(row)
    return rows


def print_rows(rows: list[dict], title: str = "") -> None:
    if title:
        print(title)
    print(
        f"{'model':<34} {'warm':>6} {'cold':>6} {'[min..max]':>15} {'pen':>6} "
        f"{'Δcold vs ref [min..max]':>26} {'Δwarm':>6} {'p50 w/c':>12} {'Δp50c':>6}"
    )
    for r in rows:
        print(
            f"{r['model']:<34} {r['warm_med']:6.2f} {r['cold_med']:6.2f} "
            f"[{r['cold_min']:5.2f}..{r['cold_max']:5.2f}] {r['penalty_med']:+6.2f} "
            f"{r['cold_diff_med']:+8.2f} [{r['cold_diff_min']:+6.2f}..{r['cold_diff_max']:+6.2f}] "
            f"{r['warm_diff_med']:+6.2f} {r['warm_p50_med']:5.2f}/{r['cold_p50_med']:5.2f} "
            f"{r['cold_p50_diff_med']:+6.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("models", nargs="+", type=Path, help="model.py files (first = reference)")
    ap.add_argument("--pollute", choices=["data", "py", "both", "code"], default="both")
    ap.add_argument("--evict-mb", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--n", type=int, default=400, help="timed calls per block")
    ap.add_argument("--warm-n", type=int, default=200)
    ap.add_argument("--data", type=Path, default=DATA / "val_shifted.npz")
    ap.add_argument("--json", type=Path, help="write raw per-repeat means here")
    args = ap.parse_args(argv)

    raw = load_raw(args.data, 2000)
    cwd = os.getcwd()
    models = {}
    for p in args.models:
        models[str(p)] = load_model(p.resolve())
        os.chdir(cwd)
    for m in models.values():
        time_block(m, raw, 2000, 0, None)
    pollute = Polluter(args.pollute, args.evict_mb)
    res = interleaved(models, raw, pollute, args.repeats, args.n, args.warm_n)
    rows = summarize(res)
    print_rows(rows, f"pollute={args.pollute} repeats={args.repeats} n={args.n} (µs, local)")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "args": vars(args)
                    | {
                        "models": [str(p) for p in args.models],
                        "data": str(args.data),
                        "json": str(args.json),
                    },
                    "raw": res,
                    "rows": rows,
                },
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
