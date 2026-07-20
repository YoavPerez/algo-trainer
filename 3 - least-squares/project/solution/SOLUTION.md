# Solution: Camera Lens Calibration from Scratch

Reference solution for `3 - least-squares/project`. Every module-3 topic appears where
it is actually load-bearing: **linear least squares / SVD** solves the DLT, **Gauss-Newton**
and **Levenberg-Marquardt** (hand-written, no `scipy.optimize`) refine the full nonlinear
model, **robust least squares / IRLS** and **RANSAC** handle two different kinds of
corruption, and the **analytical Jacobian** — the actual point of this module — is derived
end to end through the pinhole-plus-distortion pipeline via the SO(3) left Jacobian.

The through-line: **every threshold in this pipeline has to be set against the right
error source, not the smallest one.** Phase 2's RANSAC threshold has to exceed the
lens-distortion model error a homography cannot represent (~2 px), not the 0.3 px sensor
noise. Phase 4's outlier classification has to run on a Huber-robustified fit's residuals,
not the raw least-squares fit's, because the raw fit is itself dragged off by the very
outliers it's supposed to help find. Getting a threshold's *source* wrong looks fine in
isolation and fails quietly downstream.

---

## Running it

```bash
pip install numpy scipy matplotlib          # required
pip install opencv-python                   # optional, cross-checks only
cd "3 - least-squares/project/solution"

python3 main.py                # all four phases + figures + checklist   (~12 s)
python3 main.py --no-figures   # numbers only                            (~10 s)
python3 main.py --quick        # fewer RANSAC/init-sweep trials          (~7 s)
python3 test_solution.py       # 53 tests                                (~6 s)
```

`main.py` prints each phase's results and ends with the project README's evaluation
checklist marked PASS/FAIL; it exits non-zero if any criterion fails. Figures land in
`output/`. Everything renders headless (matplotlib `Agg`) — no display required, and
`cv2`/`scipy` are used only for cross-checks, never inside the solver (the README and
`FINAL_ASSESSMENT.md` Gate 2 both require the DLT and GN/LM to be from scratch).

| File | Contents |
|---|---|
| `camera.py` | pinhole+distortion model, Rodrigues `rotation_matrix`/`rotation_vector`, SO(3) `left_jacobian`, `theta` packing |
| `solvers.py` | `gauss_newton`, `levenberg_marquardt` (+ `lm_step`/`lm_step_scaled`), `huber_weights`/`irls`, `ransac_n_iterations`, `jacobian_numerical`, `covariance` |
| `phase1_simulate.py` | `simulate_calibration_dataset` — deterministic board poses, realistic outlier injection |
| `phase2_linear.py` | Hartley-normalized `compute_homography`, `ransac_homography`, `zhang_intrinsics` |
| `phase3_refine.py` | `full_residuals`/`full_jacobian` (analytic, vectorized), `refine`, covariance report |
| `phase4_robust.py` | `classify_outliers`, the naive-vs-Huber-informed rejection comparison |
| `plots.py` | the four figures |
| `main.py` | runs all four phases and grades them against the README checklist |
| `test_solution.py` | tests the math (Jacobian vs finite differences, DLT/Zhang against known ground truth, solver sign conventions, ...), not just that it runs |

### Results

```
[PASS] Phase 1: project_points matches cv2.projectPoints within 1e-6 px
       max abs diff = 1.14e-13 px
[PASS] Phase 2: linear fx,fy within ~10% (distortion biases cx,cy, as expected)
       fx 4.2%, fy 4.1% off; distortion-free control within 0.000%
[PASS] Phase 3: RMS < 0.5px noiseless, < 1.0px noisy; Jacobian max|diff| < 1e-4
       noiseless 4.20e-14 px, noisy 0.4075 px, Jacobian 7.87e-08
[PASS] Phase 4: outlier detection >= 80% recall, <= 10% false alarm
       recall 100.0%, false alarm 0.0%, final RMS 0.4016 px
[PASS] Bonus: analytic SO(3) Jacobian; scipy + cv2 cross-checks; figures render
       scipy diff 5.12e-11 px, cv2 diff 1.21e-04 px, 4 figure(s)
```

---

## The one design decision everything else follows from

**Differentiate the rotation through the SO(3) left Jacobian, not the elementwise
Rodrigues formula.**

```
d(R(phi) p)/d(phi) = -[R(phi) p]_x @ J_l(phi)

J_l(phi) = I + ((1 - cos theta)/theta^2) [phi]_x + ((theta - sin theta)/theta^3) [phi]_x^2
```

(`theta = |phi|`, `[v]_x` = `camera.hat(v)`, falling back to the `theta -> 0` Taylor series
`I + K/2 + K^2/6` to avoid `0/0`.) This is an exact identity — not an approximation valid
only near the current estimate — derived from `R(phi + delta) ~= exp((J_l(phi) delta)^)
R(phi)` for small `delta`. It is not in the notebooks (NB02–04 only differentiate
already-linear or already-scalar models); the module's `HINTS.md` and `SELF_TEST.md` never
derive a rotation Jacobian at all.

Two things follow directly from writing it this way instead of grinding through
`d(Rodrigues)/d(rvec)` component by component:

- **It vectorizes.** `phase3_refine._image_jacobian` computes the whole chain rule —
  distortion, perspective divide, rotation, translation — for every point in an image at
  once with plain NumPy broadcasting, because `hat(v) @ M`'s columns are just `v x M[:,k]`.
  The Jacobian construction that once took a Python loop over all 420 points now loops over
  10 images; `main.py`'s full run dropped from **2m20s to 12s** from this change alone (plus
  a NaN-divergence early-exit in `gauss_newton`, below).
- **It's exact enough to trust blindly.** `max|J_analytical - J_numerical| = 7.87e-08` — three
  orders of magnitude under the README's `1e-4` bar — checked both at the ground-truth
  `theta` and at a randomly perturbed one (`test_full_jacobian_matches_finite_differences_away_from_truth`),
  because a Jacobian that's only right at the answer isn't right during optimization.

Everything downstream leans on this being correct: Gauss-Newton and LM both call
`full_jacobian` every iteration; the covariance report is `sigma^2 (J^T J)^-1`; and the
Huber-IRLS reweighting in Phase 4 reuses the exact same `full_jacobian` unchanged.

---

## Phase 1 — Simulating a realistic dataset

Ten board poses, tilt 15–35° swept across a full azimuth circle (Zhang's method needs
≥ 3 distinct orientations; here all ten are distinct), depth 350–550 mm. Poses are placed
by solving `tvec` so the board's centroid lands at a chosen `(u, v, depth)`, which is what
lets `simulate_calibration_dataset` guarantee every corner stays in frame without a
rejection-sampling loop — it asserts this on every call.

**Outliers are mismatched correspondences, not random pixel jumps.** A flagged corner's
pixel position is the projection of a *different* board grid point 1–2 squares away, while
its recorded 3D coordinate stays the original one — that's what a real corner-detector
mismatch on a repetitive checkerboard actually looks like, and it produces errors of
~40–100 px, an order of magnitude above the 0.3 px sensor noise. The count per image is
Poisson (mean = `outlier_frac * 42`), not a fixed `round()` applied identically everywhere —
a uniform-everywhere count would make Phase 4's "which images have the most outliers?"
unanswerable by construction. A representative run: `[2, 3, 1, 4, 3, 3, 2, 1, 1, 2]`.

`project_points` matches `cv2.projectPoints` to `1.14e-13` px (both radial-only and with the
optional tangential extension) — floating-point noise, not an approximation.

---

## Phase 2 — DLT + Zhang's method

`compute_homography` is NB07's DLT verbatim (`Vt[-1]`, not `Vt[0]` — HINTS.md calls this
off-by-one out explicitly) wrapped in two things the notebooks only ever describe in prose
and never implement: **Hartley normalization** and **RANSAC**.

**Normalization's effect is not subtle.** On one image's 42 correspondences:

```
cond(A), normalized coordinates :      20.6
cond(A), raw pixel coordinates  :  9.08e+05   (44,000x worse)
```

Pixel coordinates are centred hundreds of pixels from the origin with a spread of hundreds
more; centring and scaling to RMS radius `sqrt(2)` before building the DLT matrix is not
optional at this coordinate scale.

**The RANSAC threshold is set by model error, not sensor noise — and the two are very
different sizes here.** A homography cannot represent radial distortion, so even
noiseless, outlier-free corners disagree with their fitted homography:

```
clean (noiseless, no outliers) homography transfer error: mean 0.38 px, max 2.26 px
```

A threshold near the 0.3 px noise floor would reject nearly every genuine corner. The
threshold used (10 px) sits comfortably above this ~2 px model-error ceiling and comfortably
below the ~40–100 px true outliers, and the result is clean: **100% recall, ~0.3% false
alarm** on the RANSAC-DLT step across the full dataset.

**Zhang's method** (`zhang_intrinsics`) is derived here from the two orthonormality
constraints per homography (`h1^T B h2 = 0`, `h1^T B h1 = h2^T B h2`, linear in
`B = K^-T K^-1`'s six independent entries), stacked into `V b = 0` and solved via the same
`Vt[-1]` SVD null-space trick as the DLT, then closed-form-inverted per Zhang (2000)
Appendix B. `extrinsics_from_homography` recovers each pose the same way (`r1, r2` from
`K^-1 h1, K^-1 h2`, `r3 = r1 x r2`, SVD-orthogonalized since only `r1, r2` are exactly
orthonormal), with a `Kinv @ h3` sign flip when it would put the board behind the camera.

The results match the README's prediction exactly:

```
fx: 4.2% off | fy: 4.1% off | cx: 2.4% off | cy: 6.5% off      (noisy + 5% outliers)
distortion-free control (same pipeline, k1=k2=0 ground truth): all four within 0.000%
```

`fx, fy` land well inside the README's ~10% band; `cx, cy` are worse (as predicted) because
Zhang's linear method has no distortion term to absorb the radial bias into — the
distortion-free control isolates this cleanly: with nothing to bias against, all four
recover to floating-point precision. This is exactly what Phase 3 exists to fix.

---

## Phase 3 — Nonlinear refinement

**Residual convention.** `r = obs - pred` (README and all seven notebooks agree — NB06
literally uses `np.concatenate([u_obs-u_pred, v_obs-v_pred])`), stacked all-u-then-all-v
per image, images concatenated in order. `J = d(r)/d(theta) = -d(pred)/d(theta)`; the step
stays `solve(J^T J, -J^T r)`.

One clarification worth stating plainly, because `HINTS.md`'s own phrasing invites the
opposite reading: it says *"if `r = model - data`, the step is `solve(JtJ, -Jtr)`"*, which
reads as though the sign of `r` determines the sign of the step. It doesn't — `-J^T r` is
correct under *either* residual-sign convention, as long as `J` is the Jacobian of `r`
itself and not of the model. `test_descent_direction_decreases_cost` checks this end to
end: a small step in the `-J^T r` direction from a non-optimal `theta` must lower the cost,
which is the thing that actually breaks under `SELF_TEST.md` Q8's classic `+J^T r` bug,
regardless of which residual-sign convention you started from.

**Scale.** `theta` has 66 entries for this dataset (`6` intrinsics `+ 10 x 6` extrinsics)
against 840 residuals, and the parameters live at wildly different scales: `fx ~ 830`,
`cx ~ 320`, `k1 = 0` at the Zhang initial guess (Zhang's method never estimates
distortion, so it starts there) but converges to `k1 ~ -0.27`; translations run to
`tz ~ 500`. `cond(J^T J)` at the Zhang initial guess is `1.71e9`. `refine()` therefore
defaults to `levenberg_marquardt(..., scaled=True)` (`lm_step_scaled`'s
`J^T J + lambda * diag(J^T J)` damping, from NB04's checkpoint / HINTS.md's project hint)
rather than plain Gauss-Newton or plain-`lambda*I` LM.

**Does the initialization strategy matter?** Yes, and undamped Gauss-Newton fails in a
specific, reproducible way — not just "slowly" but by walking into a regime where either
the cost overflows to `inf`/`nan`, or (observed directly, not merely theoretical) `J^T J`
becomes exactly singular mid-step:

```
seed   RMS0        GN                    LM (unscaled)        LM (scaled)
   0   173.5   it=29  rms=nan        it=200 rms=2.2287     it=30 rms=0.4075
   1   179.4   it=20  rms=0.4075     it=27  rms=0.4075     it=26 rms=0.4075
   2   177.5   it=18  rms=3.04e+95   it=31  rms=0.4075     it=35 rms=0.4075
   3   209.5   it=24  rms=nan        it=30  rms=0.4075     it=35 rms=0.4075
   4   172.8   it=29  rms=nan        it=87  rms=3.1960     it=67 rms=3.1960
   5   220.6   it=17  rms=nan        it=16  rms=0.4075     it=27 rms=0.4075
```

Undamped GN diverges (NaN or a huge finite blowup) in **5 of 6** random-init trials; neither
LM variant ever diverges, though both occasionally converge to a different local optimum
(seed 4, `rms=3.196` for both) — a genuine property of this optimization landscape, not a
damping-scheme artifact. `solvers.gauss_newton` mirrors NB04's `gauss_newton_safe`
(`try/except LinAlgError`) plus an explicit `isfinite(cost)` check — both are real failure
modes here (`SELF_TEST.md` Q8's causes 1 and 3), not hypothetical, and without the
`isfinite` check the solver silently burns the rest of `max_iter` once `theta` goes NaN,
since NaN comparisons are always `False` and the `||delta|| < tol` stopping test never
fires.

**Final accuracy**, on clean (no-outlier) data:

```
noiseless: RMS = 4.2e-14 px   (bar: < 0.5 px)   -- machine precision
noisy 0.3px: RMS = 0.4075 px  (bar: < 1.0 px)
```

Run unmasked on the *contaminated* dataset, the same solver reaches **RMS = 14.7 px** —
wrecked, because squared loss lets a handful of ~40–100 px mismatches dominate the fit
completely (one such point contributes as much to the cost as ~10,000 one-pixel inliers).
This gap, not a hypothetical, is what Phase 4 exists to close.

---

## Phase 4 — Robustification: hard rejection needs Huber first

The literal README recipe — threshold Phase 3's own residuals at 2 px, refit excluding
flagged points — **fails outright** here, and the reason is informative:

```
(A) naive: threshold the plain-LS fit's own (corrupted) residuals
    recall 100.0%, false alarm 60.3%   <- FAILS the <=10% bar
```

The Phase-3 fit used for classification is *itself* the RMS-14.7px corrupted one — its
systematic bias inflates nearly every inlier's residual too, so a fixed 2 px cut flags
~240 good corners along with the ~22 real ones. High recall, terrible precision: not a
threshold-tuning problem, a *which-fit-to-trust* problem.

The fix is what NB05/`HINTS.md` already teach, applied one level up: get a Huber-IRLS fit
first (down-weights each outlier's influence on the *parameters* without needing to know
which points they are), then classify against *that* fit's residuals instead:

```
(B) Huber-IRLS only, no hard classification:
    fitted [805.5  815.8  319.1  238.9  -0.285  0.091]   (RMS 14.7px on raw residuals --
    true   [800.0  810.0  320.0  240.0  -0.280  0.090]    still dominated by 22 unmoved
                                                            outlier points -- but the
                                                            PARAMETERS are already accurate)

(C) classify against the Huber fit, then a clean LS refit excluding flagged points:
    recall 100.0%, false alarm 0.0%   (bar: >=80% / <=10%)   -> PASSES
    RMS on retained inliers: 0.4016 px
```

Strategy (C)'s classification is clean because the Huber fit's residual distribution
actually separates: true inliers cluster near the 0.3 px noise floor, true outliers sit at
30+ px, with essentially nothing in between (see `output/phase4_outliers.png`, right
panel — log-scale histogram split by ground truth). Hard rejection and Huber loss are not
really competing alternatives at this outlier magnitude (~5% of points, ~40–100 px each):
**Huber is what makes hard rejection's classification step trustworthy in the first
place.** `test_robustify_naive_strategy_has_worse_precision_than_huber_strategy` pins this
down as a regression test, not just a one-off observation.

Per-image outlier counts are genuinely informative now that Phase 1 injects a
Poisson-varying count per image rather than a uniform one: `[2, 3, 1, 4, 3, 3, 2, 1, 1, 2]`
in a representative run, and the "before robustification" per-image mean-error bar chart
tracks this count closely (image 3, with 4 outliers, has the worst pre-robustification
error); the "after" bars are uniformly ~0.3–0.4 px regardless, showing the fix is not
merely "better on average" but genuinely image-independent.

---

## Cross-checks (verification only — never inside the solver)

```
hand-written LM vs scipy.optimize.least_squares:  RMS 0.407550 vs 0.407550 px (diff 5.1e-11)
final intrinsics    vs cv2.calibrateCamera:        max abs diff 1.2e-04 px, same RMS
project_points      vs cv2.projectPoints:          max abs diff 1.1e-13 px (radial + tangential)
```

The `cv2.calibrateCamera` match is the strongest end-to-end check available: it confirms
the whole from-scratch chain — normalized DLT, Zhang's method, the analytic Jacobian,
Marquardt-scaled LM — reproduces what a production calibration library computes, not just
that each piece is internally consistent.

---

## Extensions beyond the README's required scope

- **Tangential distortion (`p1, p2`)**: `project_points` accepts them (default 0, so the
  required radial-only model is unchanged unless a caller opts in); `camera.P1_TRUE,
  P2_TRUE` and the cv2 cross-check both exercise the extended model directly.
- **Analytic Rodrigues/SO(3) Jacobian**: the README's listed bonus — see "the one design
  decision" above.
- **OpenCV and scipy cross-checks**: throughout, as verification only.

## What the module's notebooks don't teach, introduced here

- **`normalize_points`** (Hartley normalization): NB07 only describes it in prose
  (exercise 2); no code, and the denormalization step (`H = T2^-1 H_hat T1`) isn't shown at
  all.
- **Covariance estimation**: NB04 exercise 5 states only `Cov(theta) ~= sigma^2 (J^T J)^-1`
  in a markdown cell; `sigma^2 = RSS/(m-n)` (the unbiased normalization, same convention
  Module 2 uses for regression standard errors) is never given anywhere in the module.
- **`zhang_intrinsics`**: README:73 flags this as deliberately absent from the notebooks —
  the one genuinely new derivation the project asks for.
