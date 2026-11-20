---
name: scoring-theory
description: Theory of the official contest Score (per-class geometric mean with a √n_k speed term, λ penalty and squared accuracy), the speed↔accuracy exchange rate, the ε floor, the Bayes-optimal decision rule with per-class weights, abstention, calibration and score_hat estimation. Use it whenever working on src/tsclf/decision, src/tsclf/metrics, thresholds, calibration, abstention, cascades or when comparing models by Score.
user-invocable: false
paths:
  - "src/tsclf/decision/**"
  - "src/tsclf/metrics/**"
  - "scripts/evaluate*.py"
---

# Score theory

Convention of this document: formulas are written in LaTeX (rendered by GitHub and by the VS Code Markdown
preview); the exact reference implementation is the code block at the end. If they disagree, the code and
`class_geomean_score` in `contest/harness.py` take precedence.

## Definition (replica of `class_geomean_score`)

For true class $k$: $n_k$ samples, $c_k$ correct, $w_k$ wrong (timeouts, exceptions and invalid outputs count as
wrong); abstentions count in $n_k$ but not in $c_k$ or $w_k$. With $a_k = c_k/n_k$ and $e_k = w_k/n_k$:

$$T_k = \max\!\Big(\varepsilon,\; \sqrt{n_k}\,\big(a_k - \lambda e_k\big)\,a_k^{2}\Big), \qquad
\text{Score} = \Big(\prod_{k=0}^{7} T_k\Big)^{1/8}$$

with $\lambda = 0.33$, $\varepsilon = 0.01$, speed exponent $\alpha = 1/2$ and accuracy exponent $p = 2$.
Our implementation must match the official one within $10^{-12}$ on random confusion matrices (tested).

## Factorization: speed × quality

With $N$ scored samples and $n_k = N\pi_k$ ($\pi_k$ = share of class $k$ in the test stream):

$$\text{Score} = \sqrt{N}\;\Big(\prod_k \sqrt{\pi_k}\Big)^{1/8}\; Q, \qquad
Q = \Big(\prod_{k}\big(a_k - \lambda e_k\big)\,a_k^{2}\Big)^{1/8}$$

- $N = \min\!\big(60/\bar t,\; 10^7,\; \text{30-min wall-clock cap}\big)$, where $\bar t$ is the mean latency of
  `predict` in seconds. Whether the second and third caps bind depends on the harness overhead (measure the
  "speed of light").
- The $\pi_k$ factor is set by the test stream, not by us. To compare models, $\sqrt{1/\bar t}\;Q$ is enough.
- With $N \gtrsim 10^5$ the sampling noise of $a_k$ is $\lesssim 0.5\,\%$: the expected Score is deterministic
  given the rates. Monte Carlo is only useful to propagate the uncertainty of the rates (bootstrap) or of the shift.

## Speed ↔ quality exchange rate

$$d\ln \text{Score} = -\tfrac12\, d\ln \bar t \;+\; \tfrac18\sum_k W_k\, da_k, \qquad
W_k = \frac{1+\lambda}{a_k-\lambda e_k} + \frac{2}{a_k}$$

Without abstention ($e_k = 1-a_k$) the denominator is $(1+\lambda)a_k-\lambda$. Values: $W(0.6)\approx 6.2$,
$W(0.8)\approx 4.3$, $W(0.9)\approx 3.8$.

- $+1$ pp on every class at $a\approx 0.8$ $\Rightarrow$ $+4.3\,\%$ of Score $\Rightarrow$ equivalent to cutting the
  latency by 8 %.
- $+1$ pp on ONE weak class ($a = 0.6$): $+0.8\,\%$; on a strong one ($a = 0.9$): $+0.5\,\%$.

## The $\varepsilon$ floor

$T_k > \varepsilon$ requires $a_k > \lambda e_k$. Without abstention: $a_k > \lambda/(1+\lambda) \approx 0.248$. A class
on the floor multiplies the Score by $(\varepsilon/T_{\text{typical}})^{1/8} \approx 0.3\text{–}0.35$. Protecting the
worst case comes first.

## Optimal decision rule (linearization of $\ln\text{Score}$)

Let $u_k(x) = p(x\mid k)\big/\sum_j p(x\mid j)$ be the posterior under a uniform prior. The test prior cancels out
(a rare class shows up less often, but each hit on it weighs $\tfrac{1}{n_k}$ more), so the rule is invariant to the
class balance of the test set. With $D_k = a_k - \lambda e_k$:

$$W_k = \frac{1+\lambda}{D_k} + \frac{2}{a_k}\quad\text{(marginal value of a hit)}, \qquad
H_k = \frac{\lambda}{D_k}\quad\text{(marginal cost of an error)}$$

$$\hat y(x) = \arg\max_j\; u_j(x)\,W_j, \qquad
\text{answer if}\;\; u_{\hat y}W_{\hat y} > \sum_k u_k H_k,\;\; \text{otherwise ABSTAIN}$$

Example: $a=0.40,\,e=0.60$ gives $W\approx 11.6$; $a=0.95,\,e=0.05$ gives $W\approx 3.5$. Weak classes win the
argmax with a third of the probability.

If every class has the same rate $a$, with $r = 1 - \lambda e/a$ the abstention threshold is

$$p^{*} = \frac{\lambda}{1+\lambda+2r} \;\approx\; 0.184\,(a{=}0.3),\; 0.124\,(0.5),\; 0.108\,(0.7),\; 0.101\,(0.9)$$

Since $\max_k u_k \ge 1/8 = 0.125$, abstaining can only pay off for classes with $a \lesssim 0.5$.

## Fitting in practice (verified in simulation)

- Full-step fixed-point iteration OSCILLATES and collapses onto a single class. Use a damped iteration,
  $\log w \leftarrow 0.8\log w + 0.2\log W(\text{stats})$, or coordinate ascent on the biases $b_k$ of
  $\hat y = \arg\max_j(\log u_j + b_j)$ maximizing the empirical Score.
- Simulation with heterogeneous per-class difficulty: argmax 81.3 → damped 99.4 → coordinate ascent 99.8
  ($+23\,\%$), at zero inference cost.
- Parameters: temperature $T$ (1) + biases $b_k$ (8) + abstention margin $\tau$ (1, or one per class). Fit them on
  out-of-fold predictions on `val_shifted`; evaluate with nested CV or bootstrap; for robustness, prefer the
  optimum of the bootstrap mean (or of its 25th percentile).
- Train with a class-balanced loss, or apply logit adjustment $z_k - \log\pi_k^{\text{train}}$, so that $u_k$ is the
  uniform-prior posterior.

## Calibration

- Temperature scaling (1 parameter, $u_k \propto e^{z_k/T}$) is the most robust option under shift.
- Isotonic: one-vs-rest, step-shaped, needs a lot of data per class and breaks the ranking when renormalizing.
- Venn-Abers / conformal: their guarantees assume exchangeability between calibration and test data, which the
  shift breaks; they also add cost to `predict`.
- Diagnostics: per-class ECE and reliability diagrams on `val_shifted`. The final criterion is `score_hat`, not ECE.

## The `score_hat` estimator

$$\widehat{\text{Score}} = \sqrt{\frac{N}{8}}\;Q, \qquad N=\min\!\Big(\frac{60}{\bar t_{\text{Colab}}},\,N_{\max}\Big),\qquad
\bar t_{\text{Colab}} = \bar t_{\text{local}}\times f_{\text{Colab}}$$

Uniform test prior by convention (that is how it reproduces the examples in the contest slides). $f_{\text{Colab}}$
comes from `experiments/colab_latency_factor.json`; $N_{\max}$ from the speed-of-light experiment
(`experiments/speed_of_light.json`). CI by paired bootstrap over the validation samples, plus the uncertainty of
$f_{\text{Colab}}$.

## Reference implementation (verified against the slide examples: 40.7, 43.0, 36.5, 86.6)

```python
import numpy as np

LAM, EPS, ALPHA, P = 0.33, 0.01, 0.5, 2

def official_score(cm: np.ndarray) -> float:
    """cm: (K, K+2); rows = true class; columns = predicted 0..K-1, abstain, failed."""
    K = cm.shape[0]
    n = np.maximum(cm.sum(1), 1)
    c = np.diag(cm[:, :K])
    w = cm.sum(1) - c - cm[:, K]
    t = n**ALPHA * (c - LAM * w) / n * (c / n) ** P
    return float(np.exp(np.log(np.maximum(EPS, t)).mean()))

def score_hat(a, e, t_bar, N_max=10_000_000) -> float:
    """Expected Score from per-class rates a, e (arrays of length K) and mean latency t_bar in seconds."""
    K = len(a)
    N = min(60.0 / t_bar, N_max)
    T = np.sqrt(N / K) * (a - LAM * e) * a**2
    return float(np.exp(np.log(np.maximum(EPS, T)).mean()))

def weights(a, e):
    """Decision-rule weights: W_k (value of a hit) and H_k (cost of an error)."""
    D = np.maximum(a - LAM * e, 1e-3)
    return (1 + LAM) / D + 2 / np.maximum(a, 1e-3), LAM / D
```
