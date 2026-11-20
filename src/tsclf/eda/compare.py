"""Comparisons between distributions: AUC with bootstrap CI, adversarial validation, pairs.

AUC conventions: ``auc(a, b) = P(B > A) + P(B = A) / 2`` for one draw of each, so 0.5 means
"no difference", 1 means every b is larger than every a. It is invariant to monotone
transformations and robust to outliers, which matters with the spikes of the test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auc(a: np.ndarray, b: np.ndarray) -> float:
    """``P(B > A)`` (Mann-Whitney U / (n_a n_b)), ties counted as 1/2."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = rankdata(np.concatenate([a, b]))
    return float((r[len(a) :].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def auc_ci(
    a, b, n_boot: int = 400, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """AUC and a percentile bootstrap CI (resampling each group independently)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    boots = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return auc(a, b), float(lo), float(hi)


def auc_table(df_a: pd.DataFrame, df_b: pd.DataFrame, cols, ci: bool = False) -> pd.DataFrame:
    """Univariate AUC (A vs B) of every column, sorted by ``|AUC - 0.5|``."""
    rows = []
    for c in cols:
        if ci:
            v, lo, hi = auc_ci(df_a[c], df_b[c])
            rows.append((c, v, lo, hi))
        else:
            rows.append((c, auc(df_a[c], df_b[c]), np.nan, np.nan))
    out = pd.DataFrame(rows, columns=["feature", "auc", "ci_lo", "ci_hi"]).set_index("feature")
    out["effect"] = (out["auc"] - 0.5).abs()
    out = out.sort_values("effect", ascending=False)
    return out if ci else out.drop(columns=["ci_lo", "ci_hi"])


def class_shift(df_a: pd.DataFrame, df_b: pd.DataFrame, cols, n_classes: int = 8) -> pd.DataFrame:
    """Per-class AUC (A vs B) of each column: ``(feature x class)`` table."""
    return pd.DataFrame(
        {
            k: [auc(df_a.loc[df_a.label == k, c], df_b.loc[df_b.label == k, c]) for c in cols]
            for k in range(n_classes)
        },
        index=list(cols),
    )


def adversarial(
    df_a, df_b, cols, seed: int = 0, folds: int = 5, n_top: int = 12, importance: bool = True
) -> dict:
    """Adversarial validation: can a classifier tell A from B?

    Trains a gradient-boosted classifier to predict "row comes from B" with stratified
    cross-validation. AUC ~0.5 means the two sets are indistinguishable with these columns;
    the top features (permutation importance on the held-out folds) say what differs.
    ``importance=False`` skips the (slow) permutation importance; ``top`` is then empty.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    X = pd.concat([df_a[cols], df_b[cols]]).to_numpy(float)
    y = np.r_[np.zeros(len(df_a)), np.ones(len(df_b))]
    aucs, imps = [], np.zeros(len(cols))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        if not importance:
            continue
        pi = permutation_importance(
            clf, X[te], y[te], scoring="roc_auc", n_repeats=3, random_state=seed
        )
        imps += pi.importances_mean / folds
    top = pd.Series(imps, index=list(cols)).sort_values(ascending=False).head(n_top)
    return {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "top": top}


def auc_scores_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """ROC AUC of ``score`` for the binary ``y`` with a class-stratified bootstrap CI95."""
    y = np.asarray(y, bool)
    pos, neg = np.asarray(score)[y], np.asarray(score)[~y]
    return auc_ci(neg, pos, n_boot=n_boot, seed=seed)


def paired_auc_delta(y, s_a, s_b, n_boot: int = 1000, seed: int = 0):
    """AUC(B) - AUC(A) on the SAME rows, with a paired, class-stratified bootstrap CI95."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    s_a, s_b = np.asarray(s_a, float), np.asarray(s_b, float)

    def delta(p, n):
        return auc(s_b[n], s_b[p]) - auc(s_a[n], s_a[p])

    boots = [delta(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(delta(pos, neg)), float(lo), float(hi)


def pair_separability(df_train, df_test, cols, pairs, seed: int = 0):
    """How separable is each class pair: train CV AUC vs AUC on the test set (with CI95).

    A gradient-boosted classifier is cross-validated on the train rows of the pair (4 folds),
    then refitted on all of them and scored on the test rows. A large drop from train to
    test means the train separation relies on something the test does not have.

    Returns
    -------
    table : pd.DataFrame
        One row per pair.
    scores : dict
        ``"p vs q" -> (y_test, score_test)``, to compare two feature sets on the same rows
        (``paired_auc_delta``).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    rows, scores = [], {}
    for p, q in pairs:
        tr = df_train[df_train.label.isin((p, q))]
        te = df_test[df_test.label.isin((p, q))]
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed)
        cv = cross_val_score(clf, tr[cols], tr.label == q, cv=4, scoring="roc_auc")
        clf.fit(tr[cols], tr.label == q)
        y_te, p_te = (te.label == q).to_numpy(), clf.predict_proba(te[cols])[:, 1]
        a, lo, hi = auc_scores_ci(y_te, p_te, seed=seed)
        key = f"{p} vs {q}"
        scores[key] = (y_te, p_te)
        rows.append(
            {
                "pair": key,
                "train_cv_auc": cv.mean(),
                "test_auc": a,
                "test_lo": lo,
                "test_hi": hi,
                "test_acc": float(np.mean((p_te > 0.5) == y_te)),
                "n_test": len(te),
            }
        )
    return pd.DataFrame(rows).set_index("pair"), scores


def dist_table(df_a, df_b, cols) -> pd.DataFrame:
    """Per column: AUC (location), KS (any difference) and sd ratio B/A (dispersion).

    The AUC misses pure changes of spread (same median, wider tails); KS and the sd ratio
    catch them. Sorted by KS.
    """
    from scipy.stats import ks_2samp

    rows = []
    for c in cols:
        a, b = df_a[c].to_numpy(float), df_b[c].to_numpy(float)
        rows.append(
            {
                "feature": c,
                "auc": auc(a, b),
                "ks": ks_2samp(a, b).statistic,
                "sd_ratio": b.std() / (a.std() + 1e-12),
            }
        )
    return pd.DataFrame(rows).set_index("feature").sort_values("ks", ascending=False)


def mean_ci(
    v, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI of a 1-D sample."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)
