# Module 7 Self-Test — IMU Preintegration (Track C)

Take **after NB01–06, before the KITTI project**. Closed-book. Passing bar: 7/8.

---

**Q1.** The IMU noise model has two stochastic processes per sensor axis. Name them, their effect over time, and which one a bias state in the filter absorbs.

<details><summary>Solution</summary>

**White noise** (noise density, units e.g. rad/s/√Hz): uncorrelated sample-to-sample jitter; integrates into a random walk in angle. **Bias random walk**: the bias itself drifts slowly. The filter's bias state absorbs the second — white noise can't be estimated, only averaged. Discretization gotcha: `σ_discrete = σ_density / √Δt` for the sample noise, `σ_bias,discrete = σ_bw · √Δt` for the walk.
</details>

**Q2.** On an Allan deviation log-log plot, which slopes identify white noise and bias random walk, and where do you read off each coefficient?

<details><summary>Solution</summary>

Slope **−1/2**: white noise — read the angle/velocity random walk coefficient at τ = 1 s. Slope **+1/2**: bias random walk — read at τ = 3 s (fit the line, evaluate its value; conventions differ, the fit is what matters). The flat bottom between them is bias instability. This is how the σ values that go into Q are measured from a static log.
</details>

**Q3.** A gyro has a constant bias of 0.01 rad/s that your integrator ignores. After 10 s, what is the orientation error? After that, roughly how does the resulting *position* error grow with time, and why?

<details><summary>Solution</summary>

Orientation: `0.01 × 10 = 0.1 rad ≈ 5.7°` — linear in t. Position: the tilt error misprojects gravity (~9.81 m/s²) into the horizontal accelerometer channels; that error integrates twice → position error grows ~**t³** for gyro bias (and t² for accel bias). This cubic explosion is why bias estimation is non-negotiable in inertial navigation.
</details>

**Q4.** Why must rotation be integrated as `R ← R · exp_so3(ω Δt)` rather than `R ← R + hat(ω)R Δt` or by adding rotation vectors?

<details><summary>Solution</summary>

Addition leaves SO(3): the matrix version drifts from orthogonality (det ≠ 1, axes shear); the rotation-vector version is wrong because rotation vectors don't compose additively unless coaxial (`exp(a)exp(b) ≠ exp(a+b)` — BCH). `exp` of the small increment stays exactly on the manifold at every step. This is the repo-wide constraint from CLAUDE.md.
</details>

**Q5.** Define `ΔR_ij` and explain precisely why it does not depend on the absolute states `R_i`, `v_i`, `p_i` — and why that independence is the whole point.

<details><summary>Solution</summary>

`ΔR_ij = R_iᵀ R_j = Π_k exp((ω_k − b_g)Δt)` — a product of body-frame increments only; the absolute pose cancels in `R_iᵀR_j`. Therefore it can be computed **once** from raw measurements between keyframes i, j. In graph optimization the states `R_i, R_j` are re-estimated hundreds of times; because the preintegrated measurement doesn't depend on them, it never needs re-integration — it's a fixed "virtual measurement" connecting the two states.
</details>

**Q6.** Gravity: where does it appear in the preintegration equations for Δv and Δp, and where is it accounted for instead?

<details><summary>Solution</summary>

It is deliberately **excluded** from the preintegrated quantities — Δv, Δp accumulate only bias-corrected accelerometer measurements rotated by ΔR. Gravity re-enters in the **residual** at the absolute-state level: e.g. `r_v = R_iᵀ(v_j − v_i − g·Δt_ij) − Δv_ij`. If gravity leaked into the integrals they would depend on absolute orientation, destroying the independence from Q5.
</details>

**Q7.** During optimization the gyro bias estimate changes by δb_g. How is `ΔR_ij` corrected without re-integrating, and what quantity had to be accumulated during integration to make this possible?

<details><summary>Solution</summary>

First-order update: `ΔR_ij(b + δb) ≈ ΔR_ij(b) · exp(J^{ΔR}_{b_g} δb_g)`, where the bias Jacobian `J^{ΔR}_{b_g} = Σ (accumulated via the right Jacobian Jr of each increment)` is built up **during** the forward integration. Same for Δv, Δp with their bias Jacobians. Valid while δb stays small; if it grows large, re-integrate once and re-linearize.
</details>

**Q8.** Sketch how the preintegration covariance is propagated (structure, not full matrices): what is the state of this little "filter", and what does the recursion look like?

<details><summary>Solution</summary>

An error-state propagation over `η = (δφ, δv, δp)` (9D; 15D with biases): at each IMU sample, `η_{k+1} = A_k η_k + B_k n_k` where `A_k` chains the increment's effect on the accumulated quantities (contains `ΔR`, `Jr`, `Δt` blocks) and `B_k` injects the white noise; covariance `Σ ← AΣAᵀ + BQBᵀ` — the same shape as a KF predict, run inside the preintegration. The result becomes the Σ that weights the IMU factor in the graph (the course's One Equation again).
</details>
