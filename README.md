# Time-series classification under a latency budget <!-- omit from toc -->

**Authors:** José Carlos Riego and Alberto Lara García

**1st place in the GDG on Campus UAM ML Contest 2026.** The task: classify 4-channel time series into 8
classes, one sample per call, against the clock. The model runs on a single CPU thread in Google Colab, and
it scores by answering as many samples as it can, as well as it can.

[![CI](https://github.com/carlosriegom/time-series-classification-ml-contest-gdg-uam/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosriegom/time-series-classification-ml-contest-gdg-uam/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)

<p align="center">
  <img src="docs/figures/podium.png" width="640"
       alt="Podium: 1st El Dúo Estocástico (203.9), 2nd AIAMBO (186.6), 3rd MARCOCOS (152.5)">
</p>

*The podium shown by the organizers at the award session ([recording](https://www.youtube.com/watch?v=k67-DOGNXZk)),
recreated without the names of the other teams' members. Scores under the wall-clock cap; without it, ours rose to
269.0 ([§7](#7-results)).*

| | |
|---|---|
| **Official result** | **1st place**: score **203.9** (mean of 3 runs; **269.0** once the organizers lifted the wall-clock cap), accuracy **85 %**, latency **31 µs** per sample ([§7](#7-results)) |
| **Model** | 60 hand-designed features computed by one generated [numba](https://numba.pydata.org/) kernel, an MLP 60 → 64 → 8 distilled from a 5-model ensemble, and 8 score-optimal decision biases. 4,424 parameters (36 KB) |
| **Latency** | **21.1 µs** per sample, measured by us with the official harness in Colab (Intel Xeon); **14.7 µs** on Colab's AMD EPYC. The official baseline: ≈ 6 ms locally, ≈ 30 ms estimated in Colab |
| **Inference dependencies** | numpy and numba only |

**Quick start** (needs [uv](https://docs.astral.sh/uv/); macOS/Linux):

```bash
git clone --recurse-submodules https://github.com/carlosriegom/time-series-classification-ml-contest-gdg-uam.git
cd time-series-classification-ml-contest-gdg-uam
make setup && make data          # environment (Python 3.13) + official data, hash-checked
make harness MODEL=model.py SRC=data/test_demo.npz BUDGET=10   # the official harness on the demo test set
```

## Contents <!-- omit from toc -->

- [1. The challenge](#1-the-challenge)
- [2. The metric and what it implies](#2-the-metric-and-what-it-implies)
- [3. What we found in the data](#3-what-we-found-in-the-data)
- [4. The model](#4-the-model)
  - [4.1 One kernel call per prediction](#41-one-kernel-call-per-prediction)
  - [4.2 The 60 features](#42-the-60-features)
  - [4.3 Why a small MLP](#43-why-a-small-mlp)
  - [4.4 Training and distillation](#44-training-and-distillation)
  - [4.5 Decision biases](#45-decision-biases)
- [5. Latency engineering](#5-latency-engineering)
- [6. Methodology](#6-methodology)
- [7. Results](#7-results)
- [8. How we worked](#8-how-we-worked)
- [9. Reproduce](#9-reproduce)
- [10. Repository layout](#10-repository-layout)
- [11. Lessons learned](#11-lessons-learned)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## 1. The challenge

- Each sample is `x.series`, a read-only `float32` array of shape **(4, 256)** that may contain NaN, plus
  `x.meta = {sample_rate, group, level}`. The model returns an `int` in 0..7, or −1 to abstain. An exception, a
  wrong type or a timeout counts as an error.
- Data: `train_100k.npz` (100,000 labelled samples) and `test_demo.npz` (400 samples, 50 per class) drawn like the
  hidden test. The organizers warned that the test **differs from train in noise, ranges and class balance**. Their
  baseline (generic features + scikit-learn gradient boosting) gets ≈ 0.41 accuracy on it.
- The official harness ([GDG-UAM/ml-contest-materials](https://github.com/GDG-UAM/ml-contest-materials), included
  here as the `contest/` submodule) runs each submission 3 times in Google Colab (CPU, one thread) and averages
  the scores:

```
 each run, in a fresh process:
 ┌──────────────┐   ┌───────────────────────┐   ┌──────────────────────────────────────────┐
 │ 1. SETUP     │ → │ 2. WARM-UP            │ → │ 3. SCORED PHASE                          │
 │ Model()      │   │ ≤ 100 samples or 5 s  │   │ one sample per call; only the time       │
 │ ≤ 120 s      │   │ not scored            │   │ INSIDE predict counts, up to 60 s        │
 │ not timed    │   │ a call > 2 s restarts │   │ a call > 0.5 s = error, > 0.75 s = end   │
 └──────────────┘   └───────────────────────┘   │ caps: 10 M samples or 30 min wall clock  │
                                                └──────────────────────────────────────────┘
```

## 2. The metric and what it implies

For each true class $k$: $n_k$ samples, recall $a_k$ (fraction answered correctly) and error rate $e_k$
(fraction answered wrongly; abstentions count as neither). With $\lambda=0.33$ and $\varepsilon=0.01$:

$$T_k=\max\Big(\varepsilon,\ \sqrt{n_k}\,(a_k-\lambda e_k)\,a_k^{2}\Big),\qquad
\text{Score}=\Big(\prod_{k=0}^{7}T_k\Big)^{1/8}$$

The harness stops when `predict` has accumulated 60 s, so it scores $N\approx 60\,\text{s}/\bar t$ samples
($\bar t$ = mean latency per call). With balanced classes, $n_k=N/8$ and the Score factorises into speed ×
quality:

$$\text{Score}\approx\sqrt{\frac{N}{8}}\;Q=\sqrt{\frac{60\,\text{s}}{8\,\bar t}}\;Q,\qquad
Q=\Big(\prod_k (a_k-\lambda e_k)\,a_k^{2}\Big)^{1/8}$$

Four consequences drove every decision:

1. **Speed: Score ∝ $1/\sqrt{\bar t}$.** Being 4× faster doubles the Score, so a 20 µs model with 70 % accuracy
   beats a perfect 1 ms one. Nothing heavy (scikit-learn, PyTorch) could run at inference time. The gain stops
   when $N$ hits the 30-minute wall-clock cap, which happens below ≈ 15 µs in Colab ([§5](#5-latency-engineering)).

   ![Expected Score of the delivered model as a function of latency, with the official results](docs/figures/score_vs_latency.png)

2. **Quality counts almost cubed.** Taking logs, $\Delta\ln\text{Score}=\Delta\ln Q-\tfrac12\Delta\ln\bar t$. At
   $a\approx0.8$, +1 point of recall in every class is worth as much as −8 % latency. The term of one class goes
   from $q(0.80)=0.470$ to $q(0.81)=0.490$ (×1.044), and $1/1.044^2=0.918$. This exchange rate decided whether a new
   feature paid for its microseconds.
3. **The worst class rules.** Without abstention $e_k=1-a_k$, so a class with $a_k<\lambda/(1+\lambda)\approx0.248$
   has a non-positive term, which the `max` lifts to $\varepsilon$. The whole Score is then multiplied by ≈ 0.27, and
   no other class can make up for it. Our first model had class 6 at 0.14.

   ![Score multiplier as one class's recall varies](docs/figures/epsilon_cliff.png)

4. **The optimal decision rule ignores the test prior.** A rare class appears less often, but each of its hits
   weighs more (the term divides by $n_k$), and the two effects cancel out. So uniform-prior posteriors plus
   **8 per-class biases** fitted to maximise the expected Score are all the decision rule needs
   ([§4.5](#45-decision-biases)). The marginal value of one more hit in class $k$,
   $W_k=\frac{1+\lambda}{a_k-\lambda e_k}+\frac{2}{a_k}$, grows as the class gets worse
   ($W(0.6)\approx6.2$, $W(0.9)\approx3.8$). The biases therefore push towards the weak classes.

<details>
<summary><b>Why abstaining never paid</b></summary>

Let $u$ be the probability that our best answer is right and $D=a-\lambda e$. Answering one sample instead of
abstaining changes $\ln T_k$ of the true class by $+(1/D+2/a)/n_k$ if right and by $-(\lambda/D)/n_k$ if wrong, so
answering pays when $u\,(1/D+2/a)>(1-u)\,\lambda/D$:

| typical recall of the class $a$ | 0.3 | 0.5 | 0.68 (our worst) | 0.9 |
|---|---|---|---|---|
| answer if $u >$ | 0.184 | 0.124 | 0.109 | 0.101 |

The highest of 8 probabilities is never below 1/8 = 0.125. With class recalls ≥ 0.5 the threshold sits below
that, so the best answer always clears it. The model never abstains. It returns −1 only for an input of the wrong
shape, which the harness never sends.
</details>

## 3. What we found in the data

The full, reproducible EDA is in [`notebooks/01_eda_data_and_shift.ipynb`](notebooks/01_eda_data_and_shift.ipynb)
(`make eda`). Highlights:

| | train | test_demo |
|---|---|---|
| samples | 100,000 | 400 |
| class balance | 16 % (class 0) → 10 % (class 7) | 12.5 % each |
| order | **sorted by class** | blocks of 5 samples of the same class |
| `level` | depends on the class (a shortcut, below) | uniform in [−4, 4] |
| NaN points | 0.73 % | 1.38 % (×1.9) |
| samples with an isolated spike | 0.14 % | **17.8 %** |

**The metadata describes measurement conditions, not the class.** We turned each hypothesis into a numerical
prediction and checked it on train and on test_demo:

| variable | hypothesis | evidence | treatment |
|---|---|---|---|
| `level` (real, [−4, 4]) | additive offset of all channels | per-channel median vs `level`: slope 1.00–1.01 ($R^2$ 0.85–0.98) | features on z-normalised channels; never a feature |
| `group` (A, B, C) | multiplies the amplitude | $\Delta\log\text{MAD}=0.693=\ln 2$ per step, every channel | scale-invariant features |
| `sample_rate` (1 or 2) | stretches time | spectral centroid ×0.69–0.79: the slow signal stretches, the high-frequency noise does not | an input feature |

**Anatomy of a sample.** ch0 and ch1 are two noisy observations of the same source (cross-correlation peak at
lag 0). ch2 responds to ch0 with a delay of ≈ 5 steps, and ch3 is a leaky integrator of ch0. The spectra of ch2
and ch3 do not depend on the class, so **the class lives in ch0 and ch1**.

![One example per class](docs/figures/eda_examples.svg)

![Role of each channel: spectra and cross-correlation with ch0](docs/figures/eda_channel_roles.svg)

**What separates the classes.** We worked by reverse-engineering the generator, not by searching for generic
features:

| classes | signature | feature that captures it |
|---|---|---|
| 1 | ch1 decoupled from ch0 | cross-channel correlation |
| 2 | dominated by low frequencies | long-lag autocorrelation |
| 4 vs 5 | class 5's source is class 4's **reversed in time** | time asymmetry of the increments (`trev`) |
| 0 vs 3 | same spectrum; class 0 has a near-constant amplitude, class 3 a Gaussian one (Rayleigh envelope) | envelope statistics |
| 6 vs 7 | same spectrum and distribution; class 7's amplitude is slowly modulated (volatility bursts of 10–30 steps), plus third-order differences | envelope autocorrelation, volatility clustering, third-order cumulants |

*The arrow of time.* Spectrum and autocorrelation do not change when a series is read backwards. Separating
4 from 5 therefore needs a statistic that is odd in time, such as the skewness of the increments. Reversing class-4
samples maps their histogram onto class 5's. Only the source (ch0/ch1) is reversed, and ch2/ch3 still lag behind
ch0, so time reversal cannot be used as data augmentation.

![Time asymmetry of class 4, class 5 and reversed class 4](docs/figures/eda_time_arrow.svg)

*The common source and its envelope.* Adding ch0 and ch1 cancels part of their independent noise. The virtual
channel `s01` (the standardised sum $z_0+z_1$) makes every higher-order statistic cleaner: the AUC of the kurtosis
on 0 vs 3 goes from 0.74 to 0.84 from the sum alone. Its envelope is computed cheaply in the phase plane:
$R_t=u_t^2+v_t^2$, where $u$ is a 3-point moving average and $v$ its central difference, both standardised. For
$s=A\sin\omega t$, $R\propto A^2$, an "energy" that does not depend on the phase. This is a cheap stand-in for the
Hilbert envelope, which would need an FFT per sample. **0 vs 3 is how much the amplitude varies, and 6 vs 7 is how
slowly it varies.** Details: [`docs/research/20261111-signal-hunt.md`](docs/research/20261111-signal-hunt.md).

**Spikes.** Single points more than 8 robust deviations away (up to ≈ 930σ), in any channel and position. They
are almost absent from train but appear in 18 % of test samples. One spike wrecks variance, skewness and kurtosis,
so the kernel detects spikes and treats them as gaps ([§4.1](#41-one-kernel-call-per-prediction)).

**Three shortcuts in the training set.** These are regularities that predict the label in train but do not exist
in the test:

| shortcut | classes | train | test |
|---|---|---|---|
| shifted `level` | 3 (+), 5 (−) | `level` > 3 ⇒ class 3 with certainty | uniform in every class |
| offset of ch3 by ±0.86 MAD | 2 (+), 6 (−) | separates 2 from 6 with AUC 0.95 | absent (AUC 0.49–0.52) |
| swapped channels | 6 (ch0↔ch2, 50 %), 3 (ch2↔ch3, 51 %) | bimodal channel scales | never |

A gradient boosting on all the statistics reaches AUC 0.95–1.00 in cross-validation on train. On test_demo, it
loses 0.40 AUC on 2 vs 6 against the same model trained without the shortcuts. Cross-validation on train cannot
detect this, because the shortcut is also in the validation folds. We neutralised the shortcuts by construction:
- Every feature is invariant to per-channel offsets (computed on z-normalised channels or, for `rel_logstd`, on
  standard deviations), so `level` and the ch3 offset are invisible. Removing them changes the features by
  < 4·10⁻⁶ and no prediction.
- Channel swaps are undone in the training data (`remove_channel_swaps`).

![The level shortcut](docs/figures/eda_shortcut_level.svg)

![The ch3 offset shortcut](docs/figures/eda_shortcut_ch3.svg)

![The channel-swap shortcut](docs/figures/eda_shortcut_swaps.svg)

**A shift model and a validation set that imitate the test.** `apply_shift_v1` turns a clean training sample into
a test-like one:
1. undo channel swaps and the ch3 offset;
2. add Student-t(3) noise at 0.1–0.2 × each channel's deviation, plus a small common part;
3. redraw `level` uniformly;
4. add isolated spikes to ≈ 17.6 % of the samples, with amplitudes resampled from test_demo's;
5. add extra NaN gaps.

Heavy tails matter: Gaussian noise of the same variance made train *more* distinguishable from test (adversarial
AUC 0.84 → 0.95), while t(3) made it less so (→ 0.75). Applied to our validation split, the shift model gives
**`val_shifted`**, the main metric.

We did not want to overfit the shift model to 400 samples, so we **cross-fitted** it: 50 times, we fitted it on
half of test_demo and measured it on the other half.

| mean over 50 splits, on the unseen half | shift v0 | shift v1 |
|---|---|---|
| mean error of the per-class recall (proxy vs test) | 0.151 | **0.071** |
| adversarial AUC, val_shifted vs test (0.5 = indistinguishable) | 0.980 | **0.724** |

The instrument changed the story: under the old shift model our first model had a `score_hat` of 92, under the
new one 26.6, close to the 25.7 it got on test_demo. The model has limits:
- the noise family was chosen by looking at the 400 samples;
- some shift remains unexplained (AUC 0.72, not 0.5), mostly in the noise of ch2/ch3.

## 4. The model

### 4.1 One kernel call per prediction

```
 x.series (4×256 float32, read-only)                 x.meta["sample_rate"]
        │                                                    │
        ▼                                                    ▼
 ┌──────────────────────────── ONE call to a generated numba kernel (3 arguments) ──────────────┐
 │ 1. clean each channel: spikes and NaN → linear interpolation; z-normalise                   │
 │ 2. virtual channel s01 = standardised (z0 + z1), the common source of ch0 and ch1            │
 │ 3. 60 features into a preallocated buffer                                                    │
 │ 4. h = ReLU(W1ᵀ f + b1)       60 → 64    (feature standardisation folded into W1, b1)        │
 │ 5. logits = W2ᵀ h + b2        64 → 8     (prior correction and the 8 decision biases in b2)  │
 │ 6. argmax → int 0..7                                                                         │
 └──────────────────────────────────────────────────────────────────────────────────────────────┘
   any exception → fallback class 7 (the largest W_k); predict never raises
```

Cleaning uses two-pass sigma clipping. The first pass estimates the mean and deviation of the finite values. The
second re-estimates them without the points beyond 6σ, then marks NaN, ±inf and points beyond 7σ as bad and
interpolates them linearly. The 7σ threshold catches every spike found in test_demo and flags ≈ 1 in 10,000 train
channels by mistake. The kernel source is **generated** from the feature list in
[`artifacts/current/config.json`](artifacts/current/config.json) ([`src/tsclf/features/v2.py`](src/tsclf/features/v2.py)),
so lags, channels and weights are compile-time constants.

### 4.2 The 60 features

| group | # | what it measures | why |
|---|---|---|---|
| `rel_logstd`, 4 channels | 4 | log deviation of each channel minus the mean of the four | relative scale between channels, independent of `group` |
| `acf` of ch0, ch1 at lags 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 | 20 | autocorrelation (rhythm, i.e. the spectrum) | classes 1, 2 and overall |
| `ddstd` of ch0, ch1 | 2 | deviation of the increments of z | roughness |
| `trev` of ch0, ch1, lag 3 | 2 | $E[d^3]/E[d^2]^{1.5}$ with $d=z_t-z_{t-3}$ | **4 vs 5** (arrow of time) |
| `corr`, all 6 channel pairs | 6 | cross-channel correlation | class 1, channel relations |
| `acfsq` of s01, lags 1, 2, 4, 8, 16 | 5 | autocorrelation of $s^2$: **volatility clustering** | **6 vs 7**, 0 vs 3 |
| `volwin` of s01 | 4 | energy dispersion in windows of 8, 16, 32 + log(max/min) | 0 vs 3, 6 vs 7 |
| `env` of s01 | 2 | envelope constancy: $\overline{\sqrt R}/\sqrt{\bar R}$ and $\text{sd}(R)/\bar R$ | **0 vs 3** |
| `trev` of s01, lags 1 and 2 | 2 | time asymmetry of the common source | 4 vs 5, a little 6 vs 7 |
| `envacf` of s01, lags 2, 4, 8, 16, 32, 64 | 6 | autocorrelation of the envelope $R$: does the amplitude have memory? | **6 vs 7**, 0 vs 3 |
| `c3` of s01, lags ±1, ±2, ±4 | 6 | third-order cumulant $E[s_t^2\,s_{t+k}]$ | **6 vs 7** |
| `sample_rate` | 1 | from `meta` | reads the ACFs in physical time |

Every feature is computed after cleaning. All but `rel_logstd` are invariant to per-channel offsets and scales
(they use z-normalised channels); `rel_logstd` is invariant to offsets and to a common scale (`group`). Each
feature has a numpy reference implementation, a test that checks the numba kernel gives the same numbers, and
robustness tests (all NaN, ±inf, constant channel, values of 10⁶, unknown `meta`).

### 4.3 Why a small MLP

- **Cost.** The whole MLP costs ≈ 0.5 µs locally; most of the time goes to cleaning and features. In Colab's CPU,
  even a single convolutional filter on the raw series added a fixed ≈ 2 µs (≈ +10 % latency).
- **The ceiling was the information, not the model.** We checked this twice:
  - a **MiniRocket bound** (6,725 random convolutional features + a linear model) added only +0.006 AUC on 6 vs 7
    over our early features. It did find room on 0 vs 3 (+0.056), which led to the M4 milestone.
  - a **convolutional teacher** (Inception-style, on the raw series + features, trained on a GPU) reached AUC 0.816
    on 6 vs 7 on our selection set (mean of 2 seeds: 0.807 and 0.824). The delivered model gets **0.819 on the
    same set** with 60 features and an MLP.
- More hidden units did not help (64 ≈ 96 ≈ 128; 32 was worse). An MLP also has a fixed, predictable cost, exports
  to flat arrays, and lets us fold the normalisation and the biases into the weights.

### 4.4 Training and distillation

**Base recipe (V7e).**
- **Data:** the ≈ 72,000 *fit* rows of our training split, as 10 copies: 1 clean (channel swaps undone) + 9 through
  the shift model at noise ×0.4–1.6. Noise ×1.0 is avoided on purpose, so training never sees the exact noise
  level used for validation.
- **Optimiser:** scikit-learn `MLPClassifier` (Adam, batch 512, early stopping). Weights are rounded to float32
  before anything is evaluated.
- **Prior:** the class prior of train is removed (*logit adjustment*: subtract $\log\pi_k^{\text{train}}$) to get
  uniform-prior scores.

**Distillation (B5, the delivered model).** Five V7e MLPs trained with different seeds make partly independent
errors. Averaging their logits raised $Q$ by 3.8 %, but it would have cost five MLPs per call. Instead, one MLP of
the same size (PyTorch, 100 epochs) was trained to imitate the ensemble's probabilities ("70 % class 6, 30 %
class 7" teaches more than "class 6"). The result keeps part of the gain at **identical latency**: same kernel,
only the constants change.
- On `val_shifted`: $Q$ ×1.019 [1.002, 1.038] (paired bootstrap, CI95).
- On test_demo: flat.

Distillation worked here, and not from the convolutional teacher, because this teacher is a function of the same
60 features the student sees.

### 4.5 Decision biases

The decision is $\hat y=\arg\max_j(\text{logit}_j+b_j)$, with the 8 biases $b_j$ chosen by coordinate ascent to
**maximise the expected Score** on a shifted hold-out, not the accuracy. The delivered values
`[+0.19, +0.09, −0.11, −0.01, −0.21, −0.21, +0.19, +0.09]` favour the weak classes 0 and 6 and penalise the easy
4 and 5. They cost nothing at inference, because they are added into `b2`. On our first model, refitting these
8 numbers alone (network untouched) lifted class 6 off the floor (recall 0.14 → 0.43) and **doubled** `score_hat`.

## 5. Latency engineering

At ≈ 28 µs, 1 µs less is worth ≈ +1.8 % of Score. From the first `predict` path of v1 (50.1 µs) to the delivered
model (21.1 µs, Intel), latency fell 2.4× (≈ ×1.54 Score). Over the same period the model grew: the V5, V6 and V7
features cost +2 %, +8 % and +8 % latency, each paid for by its quality gain.

**What we learned about how the harness measures:**
- **The local benchmark does not predict Colab.** Colab's CPU (Intel Xeon Broadwell 2.2 GHz or AMD EPYC, 2 vCPUs
  on one physical core shared with the harness itself) is different from our machines. In one case the slowest
  `predict` on our Mac was the fastest in Colab.
- **The harness times cold calls.** Between two samples the harness does ≈ 400 µs of its own work on the same core,
  so each call starts with caches full of other data and pays for every line of machine code and data it touches.
  **The footprint matters as much as the number of operations.** Storing the weights in float32, with the
  arithmetic unchanged, cut 1.3 µs in the Colab harness (29.1 → 27.8 µs, same session).
  [`scripts/cold_bench.py`](scripts/cold_bench.py) imitates this locally by polluting the caches between calls.
- **There is a fixed cost.** A probe that does almost nothing already pays ≈ 6–7 µs in Colab's harness.
- **Colab changes CPU between sessions** and varies ±15–20 %, so only same-session comparisons count.

**Design rules for the `predict` path:**
- a single call to one numba kernel with 3 arguments (series, sample rate, preallocated work buffer). This was the
  largest single gain: −39 %, 50.1 → 30.6 µs;
- weights frozen as float32 constants inside the compiled kernel;
- generated code with literal lags and channels (with runtime arrays LLVM does not vectorise, and the ACF cost 4×
  more);
- zero allocations per call;
- less machine code: one loop over channels (`chan_loops`), all lags of a feature in one loop (`fuse_more`), the
  cleaning compiled once (`fast_fill`), and a repair pass that only visits the 8-point blocks with a bad value
  (`fast_repair`);
- no Python in the call besides reading `sample_rate`. The kernel checks the shape (`shape_guard`) and answers −1
  to a wrong one;
- in the untimed setup: compile, warm up on normal, partially NaN and all-NaN inputs (read-only and writable),
  then **disable compilation**, so that no unexpected input can trigger a multi-second compilation in the scored
  phase. Finally `gc.freeze()`.

Every latency change had to give **identical predictions** (0 differences in 40,000 rows), or else have its
quality re-evaluated (E1 and V7e removed features). It was adopted only after a **same-session A/B in Colab**
([`notebooks/colab_eval.ipynb`](notebooks/colab_eval.ipynb)): 3–5 rounds with rotated order, faster on average and
in every round of 3 or in at least 4 of 5.

![Latency ratio of every adopted latency-reducing change in the Colab harness](docs/figures/latency_gains.png)

<details>
<summary><b>The ceiling: the 30-minute wall-clock cap</b></summary>

The harness scores only the time inside `predict` (60 s), but it also stops a run after 30 minutes of wall-clock
time. Per sample, the harness spends ≈ 410 µs of its own (reading, a pipe to the worker process, bookkeeping;
[`experiments/speed_of_light.json`](experiments/speed_of_light.json)). Both limits meet when
$60/\bar t = 1800/(410\,\mu\text{s}+\bar t)$, at $\bar t\approx14$ µs, or ≈ 15.4 µs with the cruder estimate the
figures use. On Intel (21 µs), $N=2.84$ M samples in ≈ 20 min: the 60 s budget binds and every microsecond pays.
On AMD (14.7 µs), $N\approx4.1$ M in ≈ 29 min: right at the edge, where more speed buys almost nothing. The
overhead was measured with the contest's file-based sample source; a slower official sample generator would lower
the cap. It did: in the official runs the wall-clock cap stopped our model after ≈ 1.1 M samples, about 34 s of
its 60 s of predict time ([§7](#7-results)).
</details>

## 6. Methodology

The official harness cannot be used to iterate. A full run with a fast model takes more than 10 minutes, and
test_demo's 400 samples give ±13 points per class. We built instruments that give an answer in seconds and
protect against fooling ourselves.

**Data roles.**

```
 train_100k.npz (100,000 labelled rows)
 ├── fixed split, seed 0, stratified
 ├── TRAIN (79,994)
 │     ├── FIT (≈ 72,000) ──────► the network is trained here: 1 clean + 9 shifted copies (noise ×0.4…×1.6)
 │     └── CALIB (7,999) ─► + shift model, 5 seeds = DEV (39,995)
 │                         · compare variants (can be looked at many times)
 │                         · fit the 8 decision biases
 └── VAL (20,006)
       ├── as is: secondary check
       └── + shift model (seed 1) = VAL_SHIFTED ◄── main metric, looked at ONCE per candidate
 test_demo.npz (400): to ESTIMATE the shift and as a final veto. Never to train or choose.
```

- **Choose on `dev`, confirm on `val_shifted`, veto with test_demo.** Picking the best of 20 variants on one set
  inflates the winner's number. `dev` absorbs that selection effect, and `val_shifted`, which took no part in the
  choice, says whether the gain holds. When the decision biases are fitted and measured on `dev`, they are
  cross-fitted in two folds. All 5 shifted versions of a row go to the same fold.
- **`score_hat`: our estimate of the official Score, computed in seconds.**
  $\widehat{\text{Score}}=\sqrt{N/8}\,Q_{\text{val\_shifted}}$ with
  $N=\min(60\,\text{s}/\bar t_{\text{Colab}},\,N_{\max})$. $\bar t_{\text{Colab}}$ is the latency measured in a
  Colab A/B when there is one; otherwise it is the local benchmark × a per-machine calibration factor. Our replica
  of the official formula matches the harness to $10^{-12}$
  ([`src/tsclf/metrics/score.py`](src/tsclf/metrics/score.py)). The estimate is only as good as the shift model
  behind `val_shifted` and the latency calibration. The official score came out at ×0.60 of it, and ×0.79 without
  the wall-clock cap; most of the gap was latency and the cap, not quality ([§7](#7-results)).
- **An improvement is real only if the paired bootstrap CI95 of Δ`score_hat` excludes 0.** The same validation
  rows are resampled for both models, so row difficulty cancels out.
  - Latency-only changes (identical predictions) are decided by the Colab A/B.
  - Changes in both quality and latency are adopted only if the latency ratio is ≤ $Q_{\text{low}}^2$, where
    $Q_{\text{low}}$ is the lower CI bound of the quality ratio. The Score then does not drop even in the worst
    plausible case.
- **Selection rule on `dev`.** Each variant is trained with 3–5 network seeds. It becomes a candidate if its mean $Q$
  beats the current model's by more than $2s/\sqrt n$, where $s$ is the spread between seeds.
- **Pre-registration.** Every experiment has a file in [`experiments/prereg/`](experiments/prereg/), committed
  *before* running, with the hypothesis, the minimal change, the success criterion and the expected latency cost.
  It also has a run record in [`experiments/runs/`](experiments/runs/). Negative results are recorded too.
  [`EXPERIMENTS.md`](EXPERIMENTS.md) has one line per experiment; the ranking is in
  [`experiments/leaderboard.md`](experiments/leaderboard.md).

## 7. Results

**Official:** 1st place, with a score of **203.9** (mean of 3 runs), accuracy **85 %** and
**31 µs** per sample. The organizers then lifted the wall-clock cap and let the runs use their full 60 s of
predict time: the score rose to **269.0**. Only the top two teams had hit the cap, and the ranking did not change
([recording of the award session](https://www.youtube.com/watch?v=k67-DOGNXZk)). Our estimates held up on quality:
`val_shifted` predicted **86.3 %** accuracy against the official **85 %**, and every per-class recall within 2 points.

**Our estimates and the official result:**

| metric | our instruments | official (mean of 3 runs) |
|---|---|---|
| per-class recall (0…7) | 0.80 · 0.99 · 0.90 · 0.84 · 0.96 · 0.96 · **0.70 · 0.68** (`val_shifted`) | 0.78 · 0.99 · 0.92 · 0.83 · 0.96 · 0.96 · **0.69 · 0.66** |
| accuracy | **0.863** (`val_shifted`) · 0.83 (test_demo, 400 samples) | **0.85** |
| quality $Q$ | 0.568 (`val_shifted`) | 0.551 |
| pair AUC: 6 vs 7 / 0 vs 3 / 4 vs 5 | 0.827 / 0.953 / ≈ 0.999 | not published |
| latency per sample | 21.1 µs (Intel Xeon Broadwell) · 14.7 µs (AMD EPYC 7B12), our runs of the harness in Colab | 31 µs |
| Score | `score_hat` ≈ 340 (Intel) · ≈ 396 (AMD) | 203.9 · 269.0 without the wall-clock cap |
| setup (compilation) | ≈ 4–5 s locally, 15–30 s in Colab (limit 120 s) | not published |

![Per-class recall of the delivered model](docs/figures/recall_per_class.png)

**Where the ×0.60 comes from.** The Score is a product, so the gap splits into factors, computed with
[`score.py`](src/tsclf/metrics/score.py):

| step | factor | Score |
|---|---|---|
| `score_hat`: quality of `val_shifted`, 21 µs (Intel) | | 340 |
| latency 21 → 31 µs: $\sqrt{21/31}$ | ×0.82 | 279 |
| quality: official recalls, $Q$ 0.568 → 0.551 | ×0.97 | 271 |
| rest, within the rounding of the published figures | ×0.99 | 269.0 |
| the wall-clock cap | ×0.76 | 203.9 |

- **Latency (×0.82).** Our own runs of the official harness on Colab's Intel CPU measured 21.1 µs; the official runs,
  31 µs. The organizers attribute the difference to the load of their sample generator, which ran in another thread
  on the same machine, with the same conditions for every team. The CPU model of the official runs was not published.
  A plausible mechanism, which we could not test: on Colab's machines the two vCPUs share one physical core, and
  the harness times cold calls ([§5](#5-latency-engineering)). A generator running on the sibling thread would then
  compete with `predict` for the core and evict its code and data from the caches between calls.
- **Quality (×0.97).** The shift model behind `val_shifted` was close (table above). The organizers removed train's
  class imbalance from the test, so the balance costs nothing: with $n_k\approx N/8$ the Score is $\sqrt{N/8}\,Q$.
- **Rest (×0.99).** From the published figures (recalls to 1 point, latency to 1 µs) the formula gives 271 ± 3
  without the wall-clock cap, consistent with the official 269.0.
- **The wall-clock cap (×0.76).** Besides the 60 s of predict time, the harness ends a run after a fixed
  wall-clock time (30 minutes in the published harness). At 31 µs, 60 s of predict time allow $N\approx1.9$ M
  samples. With the same recalls the Score scales as $\sqrt N$, so 203.9 corresponds to
  $1.9\,\text{M}\times(203.9/269.0)^2\approx1.1$ M samples, about 34 s of predict time. The official harness
  therefore spent at least 1.6 ms of wall-clock time per sample, against the ≈ 0.46 ms we had measured with the
  file-based sample source ([§5](#5-latency-engineering)).

The per-run figures (score, number of samples, end reason) were not published.

**From 0.35 to 340.** Every adopted change, measured with our estimate (`score_hat`, same `val_shifted` and same
latency calibration):

![score_hat of every adopted milestone](docs/figures/progression.png)

The biggest steps:
- **quality:** shortcut-free features with time asymmetry (v1: $Q$ ×2.8, classes 4/5 from 0.45 to 0.92) and
  understanding the common source of ch0/ch1 (V5–V7: $Q$ ×1.5);
- **latency:** the lean `predict` path (−39 %).

**What did not work** (all pre-registered and recorded in [`EXPERIMENTS.md`](EXPERIMENTS.md)):
- **More MiniRocket columns.** 8 or 12 instead of 4 did not pay for their latency, and V7e later dropped the 4
  because the envelope features covered them.
- **Small convolutional students** distilled from the convolutional teacher. None beat the current model.
- **Robust biases for the 6/7 pair.** The nominal point was already the robust one.
- **10 teachers instead of 5.** The ensemble gain flattens from 7 teachers on, probably limited by the student's
  capacity.
- **Retraining on train + val.** ≈ +0.2 %, and not verifiable once val is used.
- **Other sizes.** Hidden layers of 32 or 128 units, fewer ACF lags.
- **A fused third-order cross-moment op.** Its quality did not pay for its latency.

## 8. How we worked

- **Two people, two tracks.**
  - **Track A** (José Carlos Riego): the main feature line, the inference kernel and latency.
  - **Track B** (Alberto Lara García): alternative models (convolutional teacher, students) and the distillation that
    produced the delivered model. Track B's training files carry the `alt_` prefix.

  The two tracks shared the same "currency": selection on `dev`, confirmation on `val_shifted`, and the same latency
  prices.
- **GitHub Flow.** Short branches, PRs against `main` with green CI (lint, tests on Python 3.12/3.13, and a smoke
  run of the official harness with only `requirements.txt` installed) and the teammate's approval. Every
  deliverable version was tagged in the development repository, so `main` always held a valid submission.
- **Claude Code as a development tool.** We worked with [Claude Code](https://claude.com/claude-code), set up for
  this project: a [`CLAUDE.md`](CLAUDE.md) file with the contest rules, the metric and the evaluation protocol,
  specialised subagents (data analysis, latency, evaluation, an adversarial reviewer), skills for repeatable
  procedures such as running an experiment, and hooks that ran lint and tests automatically. The whole
  configuration is in [`CLAUDE.md`](CLAUDE.md) and [`.claude/`](.claude/).

## 9. Reproduce

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/) and ≈ 5 GB of disk for the data and the feature
cache. The environment (Python 3.13, numpy 2.4, numba 0.64) matches the Colab runtime.

```bash
git clone --recurse-submodules https://github.com/carlosriegom/time-series-classification-ml-contest-gdg-uam.git
cd time-series-classification-ml-contest-gdg-uam
make setup                          # uv sync --all-extras, pre-commit hooks, contest/ submodule
make data                           # official data (hash-checked) + fixed splits + val_shifted
make test                           # fast test suite (make test-all: everything, a few minutes)
make eval MODEL=model.py FINAL=1    # score_hat with CI on val_shifted / val / test_demo + latency
make bench MODEL=model.py           # predict latency: mean, p50, p99, max
make harness MODEL=model.py SRC=data/test_demo.npz BUDGET=10   # the official harness
make submit-check                   # clean clone + only requirements.txt + harness
```

In Colab, open [`notebooks/colab_eval.ipynb`](notebooks/colab_eval.ipynb) in a CPU runtime. It clones this
repository, installs only `requirements.txt` and runs the official harness.

**Retrain the delivered model.** The teachers are five seeds of V7e's recipe, trained by the script itself, and the
student is distilled from them:

```bash
uv sync --all-extras --group distill   # adds PyTorch (training only)
uv run python scripts/alt_distill.py --config configs/alt_v7e_ref.yaml \
    --arms B5 --student-seeds 0 --export-arm B5 --export artifacts/distill_b5
```

Then copy `config.json` and `weights.npz` to `artifacts/current/` and add `"fast_repair": true` to its
`kernel_options`, a latency-only option. The recipe is reproducible, but the bytes are not across platforms: the
delivered teachers were trained on Windows. A re-run on an Apple M3 gave a model of the same quality:
`val_shifted` accuracy 0.864 and $Q$ 0.571, against 0.863 and 0.568 delivered
([`experiments/diagnostics/20261120-distill-repro.json`](experiments/diagnostics/20261120-distill-repro.json)).
The base model alone: `uv run python scripts/train_v2.py --config configs/model_v2_v7e.yaml --export <folder>`.

Other commands: `make eda` (re-runs the EDA notebook), `make leaderboard`, `make docs-figures` (the figures of this
README) and `make help`.

## 10. Repository layout

```
model.py              contest entrypoint (class Model): loads artifacts/current, compiles and warms the kernel
requirements.txt      inference dependencies only: numpy, numba (lower bounds, no pins)
artifacts/current/    delivered model B5: config.json (feature spec, biases), weights.npz, MODEL_CARD.md
artifacts/v2_v7e/     its base model (V7e); artifacts/v1/ an earlier milestone, used by tests
src/tsclf/
  features/           numpy references + the numba kernel generator (v2.py); v0/v1 base layers
  inference/          the numba runtime that model.py imports
  decision/           score-optimal decision biases
  metrics/            replica of the official Score, score_hat, bootstrap
  data/               splits, shift model v1, channel-swap repair
  alt/                the dev selection set shared by both tracks
  eda/, report/       EDA and figure helpers (training side only)
scripts/              data, training (train_v2.py, alt_distill.py), evaluation, latency and Colab tools
configs/              shift model and training recipes
notebooks/            EDA (with outputs) and the Colab evaluation / A/B notebook
experiments/          pre-registrations, run records, leaderboard, Colab and latency measurements
docs/                 design decisions (ADRs), research notes, README figures
tests/                pytest: parity numpy ↔ numba, robustness, harness contract (markers fast/slow/robustness)
contest/              official contest materials (git submodule, read-only)
CLAUDE.md, .claude/   the Claude Code configuration we worked with (§8)
```

## 11. Lessons learned

- **The metric decides the design.** Reading the formula carefully (speed × quality, a geometric mean with a cliff)
  changed everything. A "worse" model a thousand times faster wins by a wide margin.
- **On synthetic data, understanding the generator beats the state of the art.** Features designed from hypotheses
  about how the classes are generated (arrow of time, common source, envelope) matched a large convolutional network
  (AUC 6 vs 7 on our selection set: 0.819 vs 0.816).
- **The measuring instrument matters as much as the model.** With the wrong validation set our first model looked
  3.5× better than it was. With the wrong benchmark we would have shipped the slower `predict`.
- **Measure where you are scored.** Latency changes were believed only after an A/B in Colab.
- **Pre-register and record the negatives.** It saved arguments and self-deception, especially under time pressure.
- **With more time** we would refine the shift model (ch2/ch3 noise, the common noise), keep working on 6 vs 7
  (higher-capacity students to distil larger ensembles), and ask the organizers early about the official sample
  generator, which sets the wall-clock cap.

## Citation

If this work is useful to you, please cite it ([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{riego_lara_2026_latency_tsc,
  author  = {Riego, José Carlos and Lara García, Alberto},
  title   = {Time-series classification under a latency budget: winning solution of the
             {GDG} on Campus {UAM} {ML} Contest 2026},
  year    = {2026},
  url     = {https://github.com/carlosriegom/time-series-classification-ml-contest-gdg-uam},
  license = {Apache-2.0}
}
```

## License

[Apache License 2.0](LICENSE). See [`NOTICE`](NOTICE). The contest materials (harness, API and data) belong to
[GDG on Campus UAM](https://github.com/GDG-UAM/ml-contest-materials). They are referenced as a submodule and
downloaded from their release, and they are not covered by this license.

## Acknowledgements

Thanks to GDG on Campus UAM for organising the contest and for the harness, the data and the evaluation.
