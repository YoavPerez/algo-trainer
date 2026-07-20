# Solution: Sensor Calibration with Full Uncertainty Quantification

Reference solution for `2 - statistics-for-ai/project`. Every module-2 topic appears
where it is actually needed: **maximum likelihood** fits the calibration,
**confidence intervals** bound it, the **covariance matrix** propagates it, the
**normal distribution** sets the anomaly thresholds, and **Bayesian updating** makes
the whole thing recursive.

The through-line: *a number without an error bar is not a measurement*, and getting
the error bar right is harder than getting the number right.

---

## Running it

```bash
pip install numpy scipy matplotlib      # nothing else is needed
cd "2 - statistics-for-ai/project/solution"

python main.py                # all five phases + figures   (~13 s)
python main.py --no-figures   # numbers only                (~12 s)
python main.py --quick        # fewer MC/coverage trials    (~6 s)
python test_solution.py       # 63 tests                    (~4 s)
```

`main.py` prints each phase's results and ends with the project README's evaluation
checklist marked PASS/FAIL; it exits non-zero if any criterion fails. Figures land
in `output/`. Everything renders headless (matplotlib `Agg`) — no display required.

| File | Contents |
|---|---|
| `sensor.py` | the measurement model, the README's generators, `CalibrationParams` |
| `phase1_eda.py` | linearity / homoscedasticity / normality / outlier diagnostics |
| `phase2_calibrate.py` | `calibrate`, parameter covariance, CIs, coverage study |
| `phase3_inverse.py` | `predict_temperature`, delta method, Monte Carlo, Fieller |
| `phase4_anomaly.py` | `detect_anomaly`, thresholds, CUSUM, windowed drift test |
| `phase5_online.py` | `OnlineCalibrator` — recursive Bayesian / information form |
| `plots.py` | the six figures |
| `main.py` | runs all five phases and grades them |
| `test_solution.py` | tests the statistics, not just that it runs |

### Results

```
[PASS] Phase 1: EDA plots sensible, residuals symmetric, diagnostics fire on the right dataset
       clean set passes all 4 checks; heteroscedasticity and all outliers caught
[PASS] Phase 2: 95% CIs contain the true a and b >= 90% of the time
       coverage: a 95.2%, b 95.2% over 2000 calibrations
[PASS] Phase 3: uncertainty in T propagated correctly (validated vs Monte Carlo)
       full formula within 0.09% of MC; diagonal-only off by up to 1.88x
[PASS] Phase 4: all 5 spikes flagged with <= 3 false alarms in 200 readings
       caught 5/5, 0 false alarm(s); CUSUM found the drift at index 319
[PASS] Phase 5: online == batch, and CI width decreases as ~1/sqrt(n)
       max |online - batch| = 3.2e-13; log-log slope -0.5063 (theory -0.5)
[PASS] Bonus: drift onset detected via CUSUM + sliding-window test; figures render
```

---

## The one design decision everything else follows from

**Carry the full 2×2 parameter covariance, never just the two standard errors.**

```python
cov = s2 * inv(X.T @ X)        # 2x2, and the off-diagonal is the point
```

`se_a` and `se_b` are only its diagonal. For this calibration set the correlation is

```
rho(a, b) = -0.727
```

and that number is not incidental — it has a closed form:

```
rho(a, b) = -T_bar / sqrt(mean(T^2))
```

The gain and offset of a line fit are anti-correlated whenever the temperatures are
centred away from zero (here `T_bar = 21.2 °C`). Geometrically: the fitted line
pivots about the data centroid, so tilting it up must push its intercept down. The
two errors are not separate facts about the sensor; they are two views of one
pivoting line.

Every later phase depends on this:

- **Phase 3** propagates it — dropping the off-diagonal is wrong by up to 1.88×.
- **Phase 4** standardizes residuals with it, via `(T - T_bar)^2 / Sxx`.
- **Phase 5** updates it recursively — it *is* the state of the Bayesian filter.

So `CalibrationParams` stores `cov`, and the README's `se_a`/`se_b` are exposed as
derived views of it rather than as the primary record.

---

## Phase 1 — EDA and model selection

The job is not to draw a scatter plot. It is to check the four assumptions the
other four phases rest on, **before** anything is fitted:

| Assumption | Test | Fails if |
|---|---|---|
| linearity | t-test on the `T²` coefficient | curvature the line cannot follow |
| constant variance | Breusch–Pagan | noise grows with temperature |
| Gaussian noise | Shapiro–Wilk | MLE ≠ least squares; CIs are fiction |
| no gross outliers | robust (MAD) z-score | one bad point drags the whole fit |

**A diagnostic that never fires proves nothing.** So `sensor.py` also generates two
deliberately broken datasets, and `main.py` asserts each test fires on the right
one and stays quiet on the others:

```
                      linear   const.var   Gaussian   outliers
clean                   OK        OK          OK         OK
heteroscedastic         OK      p=0.0015      OK          1 flagged
outlier-contaminated    OK        OK       p=3.6e-11      3 flagged  (exactly the 3 injected)
```

Two details worth stealing:

**Robust scale for outlier detection.** You cannot find outliers with a fit the
outliers have already corrupted. The scale comes from the **MAD**, not the standard
deviation — the median survives contamination, the mean does not. `test_solution.py`
constructs the case that separates them: 10 gross outliers inflate the std enough
that a std-based rule flags *nothing*, while the MAD rule still finds 8+.

**Centre `T` before the quadratic test.** Otherwise the `T²` and `T` columns are
near-collinear, the standard error on the quadratic coefficient inflates, and real
curvature hides behind it.

The heteroscedastic set also trips the outlier detector once (index 49, the
highest-temperature point). That is honest behaviour, not a bug: at the hot end its
noise is genuinely ~4× the cold end's, so under a *constant-variance* model that
point really is an outlier. It is the constant-variance assumption that is wrong,
which is exactly what Breusch–Pagan reports.

---

## Phase 2 — Calibration with confidence intervals

Because the noise is additive and Gaussian, maximising

```
log L = -n/2 log(2 pi sigma^2) - 1/(2 sigma^2) sum_i (r_i - a T_i - b)^2
```

over `(a, b)` is *identical* to minimising the squared residuals — the `sigma` term
does not involve `a` or `b`. That is the bridge from NB04 (maximum likelihood) to
NB06 (parameter covariance), and why "the MLE" and "the least-squares fit" are the
same object here.

```
a = 1.05099 ± 0.00262    95% CI [1.04573, 1.05626]    (true 1.05)   contains truth
b = -2.32227 ± 0.07639   95% CI [-2.47587, -2.16867]  (true -2.3)   contains truth
sigma = 0.37074          R2 = 0.999702
```

### Three choices that matter

**1. `RSS/(n-2)`, not the MLE `RSS/n`.** The README asks for the MLE of `sigma²`,
and `sigma_mle` reports it — but every *interval* uses the unbiased version. The MLE
is biased low by exactly `(n-2)/n`, because it does not know two degrees of freedom
were spent fitting `a` and `b`. Invisible at n=50 (4%), fatal at n=8 (25%), and
simulation confirms the factor to three digits:

```
E[sigma^2_MLE] / sigma^2_true      = 0.7504   (theory 0.7500)
E[sigma^2_unbiased] / sigma^2_true = 1.0005   (theory 1.0000)
```

**2. Student-t, not 1.96.** Once `sigma` is estimated rather than known, the
multiplier is `t(0.975, n-2) = 2.011`, not `1.960`. A 2.6% effect at n=48 and a 31%
effect at n=5. `test_intervals_use_t_not_normal` asserts the difference so nobody
"simplifies" it away.

**3. QR (`lstsq`), not the normal equations.** Forming `X'X` squares the condition
number, and here the columns `T` and `1` are far from orthogonal. `X'X` is still
needed for the covariance, but only after the solve.

### Validating an interval

A 95% CI is *defined* by long-run coverage, so the only honest check is to simulate
the long run — 2000 independent calibrations:

```
a: 95.2% of 95% CIs contain the true gain
b: 95.2% of 95% CIs contain the true offset
```

Both land on 95%, not merely above the project's 90% gate. A single dataset can
never tell you whether its own interval was right.

---

## Phase 3 — Inverse prediction, and the error the README warns about

Inverting is arithmetic: `T_hat = (r - b) / a`. Its *uncertainty* is the heart of
the project. Three things are uncertain — `a`, `b`, and the new reading `r` — and
the first two are correlated:

```
J_theta = [dT/da, dT/db] = [-T_hat/a, -1/a]
var(T_hat) = J_theta Sigma_theta J_theta'  +  (1/a^2) sigma^2
```

### The algebra check that catches a dropped cross term

The matrix form must reduce **exactly** to the textbook inverse-prediction variance:

```
var(T_hat) = (s^2 / a^2) [ 1 + 1/n + (T_hat - T_bar)^2 / Sxx ]
```

It does, to `5.6e-17`. This is the single best test in the project, because the
diagonal-only version *does not* reduce to it. Reading the three terms answers "when
is uncertainty large?" directly:

| term | meaning | how to reduce it |
|---|---|---|
| `1` | noise in this reading | average more readings (see below) |
| `1/n` | uncertainty in the line's height | more calibration points |
| `(T-T_bar)²/Sxx` | **extrapolation penalty** | calibrate over a wider span |

…and all of it divided by `a²`, so a low-gain sensor amplifies every error on
inversion.

### What the diagonal-only formula actually does

Validated against 200,000 Monte-Carlo draws from the full covariance (calibration
term only, so the reading-noise floor does not mask the comparison):

```
      T   full JSJt    diagonal  MonteCarlo   full/MC   diag/MC
  -20.0     0.11418     0.08813     0.11421     1.000     0.772
    0.0     0.07269     0.07269     0.07272     1.000     1.000
   25.0     0.05077     0.09573     0.05082     0.999     1.884
   80.0     0.15475     0.21220     0.15478     1.000     1.371
```

The full form tracks Monte Carlo to within **0.09%** everywhere. The diagonal-only
form is off by up to **1.88×** — and note two things the project brief's phrasing
does not quite capture:

1. **The error is signed, and flips.** The missing cross term is
   `(2 T_hat / a²)·cov(a,b)`, which is negative for `T_hat > 0` and positive for
   `T_hat < 0`. So diagonal-only *over*-states the error above 0 °C and
   **under**-states it below — and under-stating is the dangerous half.
2. **The formulas agree exactly at `T_hat = 0`, not at the centroid.** At
   `T_hat = 0` the derivative `dT/da = -T_hat/a` vanishes, killing the cross term.
   The worst case is near `T_bar`, which is precisely where the true uncertainty is
   *smallest* — the error is largest where you are most likely to trust the number.

### When it reaches the final answer

With a single reading, the `sigma/a = 0.353 °C` noise floor dominates and dilutes
the mistake to 2.6%. Average 100 readings and the floor drops tenfold, the
calibration term takes over, and the full error passes straight through:

```
single reading at T=25 : full 0.3564   diagonal 0.3655   (+2.6%)
mean of 100 readings   : full 0.0618   diagonal 0.1020   (+65.0%)
```

**The better your instrument, the more the correlation matters.**

### The exact interval, for completeness

`T_hat` is a *ratio* of uncertain quantities, so it is not exactly normal; the delta
method only linearises it. `fieller_interval` inverts the exact t-test instead. It
is governed by `g = t² var(a)/a²` ≈ "how significant is the gain":

- Here `g = 2.5e-05`, and the two intervals differ by **0.0015 °C** — linearisation
  is entirely safe.
- As `g → 1` the gain stops being distinguishable from zero, the quadratic loses its
  real roots, and the honest interval becomes **unbounded** — a possibility the delta
  method cannot express at all. `test_fieller_is_unbounded_when_the_gain_is_not_significant`
  constructs that sensor and checks it.

---

## Phase 4 — Anomaly detection

Two failure modes needing two detectors. A pointwise test can never catch drift
(that is what "slow" means); an accumulating test is slow on spikes.

### The threshold is where solutions go wrong

The README asks what threshold gives a 1% false-alarm rate. The literal answer is
`z = 2.576`. But you are not testing one reading — you are testing 200. At 1% each,
the expected number of false alarms is 2, and the count is Poisson, so `P(≥4) = 14%`.
Measured over 400 streams:

| threshold | z | recall | mean false alarms | meets "≤3" gate |
|---|---|---|---|---|
| per-reading, 1% | 2.576 | 100% | 3.10 | **60% of streams** |
| stream-level (Šidák), 1% | 4.054 | 100% | 0.05 | **100% of streams** |

A detector that fails its own acceptance criterion four times in ten is not
shippable. The fix is the multiple-comparisons correction — solve for 1% *over the
whole stream*:

```
alpha_per_reading = 1 - (1 - alpha)^(1/n_tests)
```

Nothing is lost: the spikes are ±22σ events, so raising the bar from 2.58 to 4.05
still catches every one. Both are reported; the stream-level one is the default.

The residual is also standardized against `sigma^2 [1 + 1/n + (T-T_bar)^2/Sxx]`, not
`sigma` alone — the same three terms as Phase 3, so the detector does not cry wolf on
out-of-range readings.

### Drift: reporting what the data can actually support

The README's stream drifts by `0.002 × 49 = 0.098` units — **0.24σ**, well under the
noise. No honest pointwise detector can find that, and this solution says so rather
than tuning until something fires. `generate_drift_stream` supplies a fault worth
alarming on (7.5σ over 300 samples), and the detectors are scored on it:

```
CUSUM (k=0.5, h=6.40):          alarm at index 319   (+19 after true onset 300)
windowed refit, z-test:         alarm at window ending 375
windowed refit, CI-overlap:     alarm at window ending 425
```

Three things this exercised:

**`h` is a false-alarm budget, not a magic number.** It is calibrated by simulation
to a specified in-control average run length (ARL0 = 2000 samples between spurious
alarms). A first attempt used `k=0.25, h=6`, which has ARL0 ≈ 123 — it "detected"
drift at index 38 of a stream whose drift starts at 150. That is noise-chasing, and
only calibration exposes it. The routine reproduces the textbook `k=0.5, h=4 →
ARL0 ≈ 168`, which is how we know it is right.

**Spikes must not alias into drift.** One +22σ spike dumps 22 units into the CUSUM
and trips it instantly, so a spike would be reported as drift. Readings already
flagged as spikes are zeroed before accumulation; `test_spikes_do_not_masquerade_as_drift`
asserts that injecting a spike does not change what the drift detector says.

**CI overlap is the weaker test.** The README suggests comparing intervals for
overlap, and both are implemented — but non-overlap implies significance while
overlap does *not* imply its absence. On the same data the correct z-test on the
difference (`var = se_win² + se_cal²`) alarms 50 samples earlier.

---

## Phase 5 — Online calibration

NB08 teaches the *batch* posterior. Refitting on every reading costs O(n) work and
O(n) memory forever. The recursive form uses the one property that makes Bayes
sequential — **posterior after n observations = prior for observation n+1** — to do
the same job in O(1):

```
Lambda <- Lambda + x x'      # x = [T, 1]
eta    <- eta + x r
alpha  <- alpha + 1/2
```

This is not an approximation. With the default (reference) prior the recursive
posterior *is* the least-squares fit:

```
max |online - batch| over (a, b, sigma, cov) = 3.2e-13
```

### Three design choices

**Normal-Inverse-Gamma, so `sigma` is learned too.** Treating `sigma` as known would
give overconfident intervals early, when almost nothing is known about the noise.
NIG is conjugate, stays closed-form, and makes the marginal posterior of `theta`
Student-t — the t-distribution appearing for exactly the reason it did in Phase 2.

**Information form (`Lambda`, `eta`) rather than (`mu`, `Sigma`).** This is what
lets the default prior be uninformative: infinite variance is not representable, but
*zero precision* is. Setting `Lambda_0 = 0, alpha_0 = -1` makes `alpha_n = (n-2)/2`
and `beta_n = RSS/2`, so `beta_n/alpha_n = RSS/(n-2) = s²` — the Bayesian credible
interval and the frequentist confidence interval coincide exactly. In Module 6 this
same trick is the information filter.

**`is_determined` is explicit.** With a flat prior the posterior is improper until 3
points at 2+ distinct temperatures. Calibrating at a *single* temperature never
determines it, no matter how many readings — you genuinely cannot separate gain from
offset that way. It raises rather than returning a confident wrong answer.

### The Kalman connection

`kalman_update` rewrites the same step in gain form and agrees to `5e-15`:

```
S = x' P x + R;   K = P x / S;   mu += K (r - x' mu);   P = (I - K x') P
```

**The Kalman filter is recursive Bayesian linear regression** applied to a state that
also moves between measurements. Meeting it here makes Module 6 a special case
rather than a new idea.

### The 1/√n rate — and the trap in it

```
random arrival order : -0.5063 ± 0.0254     (theory -0.5, the CLT rate)
sorted arrival order : -1.5341
```

The second number is not a bug, and it is the most useful thing in this phase.
`generate_sensor_data` returns temperatures **sorted**, so replaying it in order is
not i.i.d. sampling — it is a calibration whose temperature *range* keeps widening.
`Sxx` then grows like `n³` rather than `n` (count grows linearly, spread
quadratically), and since `se_a = sigma/sqrt(Sxx)` the interval narrows like
`n^-1.5`.

That is a genuinely *faster* rate than the CLT's, and the practical lesson outranks
the plot: **widening the range you calibrate over beats adding points inside it.**
Experimental design beats sample size. But it is not the CLT's claim, so verifying
`1/√n` requires shuffling to restore i.i.d. arrival.

Two further precautions, since a slope is easy to fake:
- fit only `n ≥ 20`, because the Student-t multiplier is still falling steeply below
  that (2.78 at n=5 → 2.09 at n=20) and steepens the apparent slope;
- average over several shuffles — one replay of n=50 has a slope standard deviation
  of 0.22, so any pass/fail gate on it would be a coin flip.

---

## Figures

| File | Shows |
|---|---|
| `phase1_eda.png` | clean / heteroscedastic / contaminated side by side — the fits look identical, the residuals do not |
| `phase2_diagnostics.png` | fit, residuals vs fitted, QQ-plot, CI coverage |
| `phase3_inverse.png` | prediction band, the band at readable scale, full vs diagonal vs Monte Carlo, and the signed ratio |
| `phase4_anomaly.png` | z-scores (symlog) with both thresholds and the false alarms each produces |
| `phase4_drift.png` | CUSUM path vs true onset; windowed offset refits with CIs |
| `phase5_online.png` | parameter traces with shrinking CIs; the log-log rate check |

---

## Tests

`test_solution.py` runs 63 checks with no pytest dependency. The bar is that an
uncertainty estimate silently wrong by 2× still produces plausible numbers and
pretty plots — so wherever an independent answer exists, it is used:

| Claim | Checked against |
|---|---|
| delta-method covariance | the textbook closed form (algebra, `1e-12`) |
| both of those | 200k-sample Monte Carlo (empirical, <2%) |
| `calibrate` | `scipy.stats.linregress` on every shared quantity |
| recursive posterior | the batch least-squares fit (`1e-10`) |
| Kalman-form update | the information-form update (`1e-10`) |
| confidence intervals | their own coverage definition (600 simulations) |
| MLE `sigma²` bias | its known `(n-2)/n` factor |
| CUSUM threshold | the published `k=0.5, h=4 → ARL0 ≈ 168` |

Plus the negative tests that keep the positive ones honest: that the diagonal-only
formula does **not** match the closed form, that the drift detector stays silent on
stable streams, that a spike is not reported as drift, and that a single-temperature
calibration is refused rather than answered.

---

## Connection to AI/ML

| Phase | ML analogue |
|---|---|
| 1 | EDA and assumption checking before training |
| 2 | model fitting with statistical validation — and why a val-set metric needs an error bar |
| 3 | inference with calibrated uncertainty; the covariance-vs-diagonal mistake is exactly the one made by treating a network's output variances as independent |
| 4 | out-of-distribution detection, and the multiple-comparisons problem behind every "flag anomalies in production" system |
| 5 | continual / online learning; the conjugate update underneath Kalman filters, Bayesian optimisation, and bandit algorithms |
