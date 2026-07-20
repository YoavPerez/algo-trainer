# Solution: Motion Capture Pose Estimator

Reference solution for `1 - linear-algebra/project`. Every module-1 topic shows up
in its natural habitat: **transform matrices** build the kinematic tree, the
**Jacobian** inverts it, the **SVD** denoises the input, and **eigenvalues/PCA**
compress the output.

---

## Running it

```bash
pip install numpy matplotlib pillow      # nothing else is needed
cd "1 - linear-algebra/project/solution"

python main.py                # full pipeline + figures + animation  (~45 s)
python main.py --no-figures   # numbers only                          (~2 s)
python test_solution.py       # 34 tests                              (~30 s)
```

`main.py` prints each phase's results and ends with the project README's
evaluation criteria marked PASS/FAIL; it exits non-zero if any criterion fails.
Figures land in `output/`. Everything renders headless (matplotlib `Agg`, GIF via
Pillow) — no display and no ffmpeg required.

| File | Contents |
|---|---|
| `skeleton.py` | `SkeletonModel` (kinematic tree, bone lengths, layout conversions), `synthesize_pose_sequence` |
| `phase1_transforms.py` | 4×4 homogeneous transforms, chain composition |
| `phase2_denoise.py` | `denoise_keypoints`, rank selection |
| `phase3_ik.py` | forward kinematics, analytic Jacobian, damped-least-squares IK |
| `phase4_pca.py` | `PoseSpaceModel` — `fit` / `encode` / `decode`, anomaly scoring |
| `phase5_visualize.py` | figures and the animated demo |
| `main.py` | runs all five phases and grades them |
| `test_solution.py` | tests the math, not just that it runs |

### Results

```
[PASS] Phase 1: transforms compose correctly along root->wrist
       max error 0.0e+00
[PASS] Phase 2: SVD denoising cuts noise without losing motion
       RMSE 0.0208 -> 0.0053
[PASS] Phase 3: arm-chain IK residual < 1e-3, damping handles singularities
       residual 3.4e-11, Jacobian error 2.2e-10
[PASS] Phase 4: PCA retains 90% of variance in <= 5 components
       1 component(s), anomaly 8.5x the normal max
[PASS] Phase 5: animation and figures render without crashing
       5 file(s) written
```

---

## The one design decision everything else follows from

Pick the parameterisation first; the rest of the project is downstream of it.

```
x = [root_x, root_y, θ_0, ..., θ_14]                       17 numbers
```

`θ_b` is bone *b*'s angle **relative to its parent bone**. Bones hanging directly
off the hip measure their angle in world coordinates.

Three properties make this the right choice:

1. **Bone lengths are constants, not unknowns.** A skeleton has 16 joints = 32
   coordinates, but only 17 real degrees of freedom. Fitting angles instead of
   positions bakes in "bones are rigid" as a hard constraint rather than a penalty
   you hope the optimiser respects. This is what makes the output a *pose* rather
   than 16 loose points.
2. **Relative angles make the Jacobian a tree traversal.** Rotating a shoulder
   carries the whole arm with it, automatically, because the child's angle is
   measured in the parent's already-rotated frame.
3. **No gauge freedom.** Letting root-attached bones absorb the root's orientation
   avoids a redundant global-rotation parameter. A redundant parameter would make
   `JᵀJ` exactly singular — survivable with damping, but it is better to not
   create the problem.

The same convention drives Phase 1 and Phase 3, so a transform chain and a forward
kinematics call are two spellings of one function.

---

## Phase 1 — Coordinate frames as 4×4 transforms

Each joint gets a frame whose x-axis points **along the bone entering it**. A bone
is then a rotation followed by a translation along the new x-axis:

```
T_local(b) = Rz(θ_b) · Translate(L_b, 0, 0)
T_global(joint) = T_global(root) · T_local(b₀) · T_local(b₁) · ... · T_local(b_k)
```

Why homogeneous 4×4 rather than a 2×2 rotation plus a separate offset: rotation is
linear but translation is not, so a rigid motion is *affine* and has no 2×2 matrix.
Lifting into homogeneous coordinates buys back linearity — every rigid motion
becomes a single matrix, and composition becomes multiplication. That is the whole
reason robotics runs on 4×4s, and it is what lets `T_global` be a plain product.
We embed the 2D problem in 3D (`z = 0`, rotation about z) so the code is one `Rz`
away from the 3D version.

`build_skeleton_transforms(keypoints_2d)` reads angles *and* bone lengths off the
observed keypoints, so the composed chain reproduces the input exactly. The
verification is the criterion from the README: walk `hip → spine → neck →
l_shoulder → l_elbow → l_wrist` multiplying local transforms, and compare against
the global transform — **max error 0.0e+00** (bit-identical; the same
floating-point products in the same order). Comparing against the original
keypoints gives 2.8e-16, one rounding step.

The tests also check what "rigid transform" actually asserts: `RRᵀ = I`,
`det R = +1` (a rotation, not a reflection), and a `[0 0 0 1]` bottom row.

---

## Phase 2 — SVD denoising, and why the standard rule of thumb fails here

Stack the sequence into `X` of shape `(100 frames, 32 coordinates)`, remove the
column mean, and keep the top-k singular triplets. By Eckart–Young this is the
*optimal* rank-k approximation in Frobenius norm — not a heuristic smoother but
the provably best one at that rank. (`test_truncated_svd_is_optimal_rank_k` checks
it against random rank-k competitors.)

Centring first matters: the mean is the average standing pose, a rank-1 term that
would otherwise consume one of the k components describing something already known.

**Choosing k is the interesting part.** The obvious rule — "keep 95% of the
energy" — gives **k = 22**, i.e. keep essentially all the noise. It fails for a
structural reason worth internalising:

> The signal occupies **1** direction. The noise is i.i.d. across all **32**, so it
> contributes 31 comparable singular values whose *combined* energy is a large
> fraction of the total. Energy thresholding implicitly assumes the discarded tail
> is negligible; when noise is spread thin over many dimensions, it isn't.

The spectrum itself gives the answer directly:

```
singular values: 1.482 | 0.343 0.299 0.275 0.269 0.265 0.261 0.249 ...
                  ↑ signal    ↑ flat noise plateau
```

One value 4.3× above a flat plateau. `choose_rank` takes the largest ratio
`s[i]/s[i+1]` — the elbow — and returns **k = 1**. Every subsequent ratio is ~1.05,
so the choice is unambiguous. `noise_floor_rank` offers an independent estimate
(σ·(√N+√d), the Marchenko–Pastur edge) and agrees within one.

k = 1 is *correct*, not merely convenient: the generator drives the entire gait
from a single phase variable `sin(t)`, so the centred ground truth is exactly
rank 1. The spectrum plot shows the ground-truth singular values collapsing to
1e-16 after the first — the elbow heuristic recovers the true rank from noisy data
alone, and the ground-truth sweep independently confirms k = 1 minimises the error.

| | RMSE vs truth |
|---|---|
| raw | 0.02082 |
| denoised (k=1) | 0.00531 |

**3.9× better** — and the motion survives: correlation with the true motion is
0.983 and 102% of its energy is retained. Both halves of the criterion are checked,
because a filter that returns the mean pose would also "reduce noise".

---

## Phase 3 — Joint angles by Jacobian IK

Forward kinematics walks the tree from the root:

```
φ_b        = θ_b + φ_parent(b)                       accumulated world angle
p_child(b) = p_parent(b) + L_b · [cos φ_b, sin φ_b]
```

### The Jacobian

`f: ℝ¹⁷ → ℝ³²`, so `J` is 32×17. Every entry follows from one geometric fact:
rotating joint *b* sweeps everything downstream of it around *b*'s pivot, and the
derivative of a rotation is that offset turned 90°.

```
∂p_j/∂θ_b = perp(p_j − pivot_b)   if bone b is on the root→j path,  else 0
∂p_j/∂root = I
                                                   with perp([x,y]) = [−y,x]
```

No trigonometry, no chain rule by hand: read the positions off the forward pass and
subtract. Notebook 04's 2-link arm Jacobian is this rule with a two-bone path — the
generalisation to a tree is the "is b an ancestor of j" test, and nothing else.

Two tests pin this down: agreement with central finite differences to **2.2e-10**,
and the sparsity structure — the left-elbow column must be exactly zero for every
joint in the right leg, and nonzero for the left wrist.

### Solving: damped least squares inside Levenberg–Marquardt

```
δx = Jᵀ(JJᵀ + λ²I)⁻¹ e   ≡   (JᵀJ + λ²I)⁻¹ Jᵀ e
```

The two forms are algebraically identical for any λ > 0 (`test_dls_dual_forms_agree`
verifies it, and it is the same primal/dual identity behind ridge regression).
`dls_step` picks by shape — with 32 residuals and 17 unknowns the right-hand form
inverts 17×17 instead of 32×32 — but the *idea* is the left one: λ → 0 recovers the
plain pseudoinverse of notebook 04.

λ is not fixed. Each iteration takes a step, accepts it if the cost dropped
(and relaxes λ by 3×, moving toward fast Gauss–Newton), or rejects it and damps 10×
harder. That is Levenberg–Marquardt, and it removes the hand-tuned learning rate
that plain pseudoinverse IK needs.

### What damping actually buys — the near-singular demo

The classic pathology, reproduced with the root pinned and only the wrist tracked
(so `J` is square) and the arm all but straight:

```
smallest singular value of J: 1.06e-04
pinv : max joint step   469.6063 rad, final error 0.4119
dls  : max joint step     0.0019 rad, final error 0.0500
```

`J⁺` inverts a 1e-4 singular value and demands a **469 radian** joint rotation —
75 full turns — to buy a millimetre of reach, and then flails. DLS replaces
`1/σ` with `σ/(σ² + λ²)`, which rolls off to zero as σ → 0 instead of exploding.
Steps stay at 0.002 rad, and the arm settles pointing straight at the target it
cannot reach, leaving a residual of exactly 0.0500 — the distance it is out of
reach. That is the *correct* answer to an impossible request.

### Results

The graded gate is the arm chain from a cold start (`θ = 0`, no warm start):
converges in **5 iterations** to a residual of **3.4e-11**, eight orders of
magnitude inside the 1e-3 requirement, recovering (−115°, 55°) exactly. The
convergence plot shows the error squaring each iteration — Gauss–Newton's quadratic
convergence, visible as a cliff on a log axis.

Two things make the full-body sequence work:

- **Bone-length calibration.** The synthetic limbs are not perfectly rigid (some
  offsets breathe with the gait), so lengths are fitted as the *median* observed
  length per bone — median, not mean, so a few bad frames cannot drag a bone along.
  Recovered lengths land within a few millimetres of nominal (`hip→spine` 0.2985 vs
  0.30).
- **Warm starting.** Each frame starts from the previous frame's solution. IK is
  non-convex — a 2-link arm has two solutions, elbow-up and elbow-down — so a cold
  start per frame can flip branches or jump 2π between adjacent frames. Warm
  starting keeps the trajectory on one continuous branch, which is what makes the
  Phase 4 PCA meaningful. `test_sequence_angles_are_continuous` enforces it.

Final: mean per-joint residual **0.0053**, floored by the ~0.0038 model/data
mismatch. It cannot go to zero, and it *shouldn't* — a rigid-bone model fitting
non-rigid data should leave exactly that much on the table. On perfectly rigid
input the solver recovers the generating angles to 1e-5
(`test_full_body_ik_recovers_exact_angles`).

---

## Phase 4 — The pose space

Stack the fitted angles into `(100 frames × 15 angles)` and take the
eigendecomposition of the covariance (`eigh` — symmetric PSD, so real non-negative
eigenvalues and orthogonal eigenvectors, the route from notebooks 05/08).

```
explained variance: 0.98113  0.01880  0.00006  5e-07  9e-09 ...
components for 90% variance: 1        (criterion: ≤ 5)
```

**One component** carries 98.1% of the variance. The gait is a single coordinated
whole-body movement, so a 15-dimensional angle vector compresses to *one number*
per frame with a 0.70° reconstruction error against a 72° pose spread. PC2 (1.9%)
is the second harmonic — visible in the pose-space scatter, where the frames trace
a clean closed 1D curve through PC1/PC2 rather than a blob. That curve *is* the
gait cycle: a periodic motion embedded in a 15-dimensional space, recovered from
nothing but a covariance eigendecomposition.

Eigenvectors are sign-normalised (largest-magnitude entry positive) so a refit
cannot silently flip a basis pose — eigenvectors are only defined up to sign, and
downstream code comparing codes across fits would otherwise break mysteriously.

### Anomaly detection needs more than Mahalanobis distance

The obvious detector is Mahalanobis distance in the top-k subspace (Hotelling's
T²), scaling each coefficient by `1/√λᵢ` so "4 units out along a direction the
data never uses" outranks "4 units out along the main gait axis".

It has a blind spot, and it is the interesting case: **a pose whose weirdness is
orthogonal to every retained component is invisible to it.** Perturb a pose purely
along discarded component 10 and its Mahalanobis distance is unchanged to 15
digits — while being exactly the kind of never-before-seen movement you built the
detector for.

`anomaly_score` adds the Q statistic — squared reconstruction residual outside the
subspace, normalised by `Σλᵢ` for i ≥ k, which the eigenvalues already tell us:

```
score = √( Σ_{i<k} cᵢ²/λᵢ  +  Σ_{i≥k} cᵢ² / Σ_{i≥k} λᵢ )
```

A 70° elbow deviation injected into one frame scores **8.5× the maximum normal
frame**, and the off-subspace outlier that Mahalanobis alone rates as perfectly
normal is flagged too.

---

## Phase 5 — The demo

`output/phase5_demo.gif` — 100 frames, four panels:

1. raw noisy keypoints
2. SVD-denoised keypoints
3. the skeleton reconstructed from fitted angles (green) over the denoised
   observation (blue halo), with live joint angles in degrees
4. all poses in PC1/PC2 space, current frame highlighted with a trail

Plus static diagnostics: `phase2_svd_spectrum.png` (spectrum, energy curve, and the
ground-truth rank sweep), `phase3_ik_convergence.png` (log-scale convergence),
`phase4_pose_space.png` (scree plot + pose-space scatter), `phase5_frame.png`.

---

## Testing

34 tests, runnable standalone (`python test_solution.py`) or under pytest. They
check mathematical properties rather than golden outputs:

| Property | Test |
|---|---|
| Transforms are rigid: `RRᵀ=I`, `det R=+1` | `test_transforms_are_rigid` |
| Chain composition reproduces global transforms | `test_chain_composition` |
| Truncated SVD beats random rank-k competitors (Eckart–Young) | `test_truncated_svd_is_optimal_rank_k` |
| Spectrum-chosen k matches the ground-truth optimum | `test_denoising_beats_raw` |
| Analytic Jacobian == finite differences | `test_analytic_jacobian_matches_finite_differences` |
| Jacobian sparsity follows the tree | `test_jacobian_sparsity` |
| DLS primal form == dual form | `test_dls_dual_forms_agree` |
| IK recovers known angles from a cold start | `test_full_body_ik_recovers_exact_angles` |
| Unreachable targets stay finite | `test_ik_handles_unreachable_target_gracefully` |
| PCA components orthonormal, eigenvalues == projected variances | `test_pca_*` |
| Q statistic catches what Mahalanobis misses | `test_anomaly_score_catches_off_subspace_outliers` |
| Rank selection holds up on short sequences | `test_rank_selection_is_robust_to_sequence_length` |

Several tests exploit the same trick: generate data with `forward_kinematics` from
known angles, then check the solver recovers them. When ground truth exists by
construction, "did it converge" becomes "is it correct".

---

## Notes and limitations

- **2D by design.** Per the project README, we fit *planar* joint angles whose
  forward kinematics reproduce the 2D keypoints. Recovering true 3D angles from a
  single view is ill-posed (the front/back depth flip), and the synthetic data has
  no 3D ground truth to check against. The residual criterion here is genuinely
  checkable, which is the point.
- **Neither bonus is implemented** — real MediaPipe input, and stereo lifting to
  true 3D angles. The `SkeletonModel` / IK code generalises to 3D by swapping the
  scalar angle for a rotation (Module 5's `exp`/`log` maps), which is precisely
  where the curriculum goes next.
- **The residual floor is real.** Roughly 0.004 of the 0.0053 mean residual is
  model/data mismatch — the generator's non-rigid limbs. A rigid model *should*
  leave that behind rather than contorting to absorb it.
- `synthesize_pose_sequence` is the README's generator with `noise_scale` and
  `seed` exposed. `noise_scale=0.0` yields the noise-free ground truth, which is
  what makes Phase 2's claims measurable instead of merely plausible; random draws
  keep the same order and shapes, so the clean sequence is exactly the signal
  underlying the noisy one.
