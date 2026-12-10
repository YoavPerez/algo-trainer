# Module 9 Self-Test — MAP & Factor Graphs (Capstone)

Take **after NB01–04, before Part C of the final assessment**. Closed-book. Passing bar: 7/8.

---

**Q1.** Write the MAP objective and circle what distinguishes it from MLE. What happens to the MAP solution as the prior covariance Σ₀ → ∞?

<details><summary>Solution</summary>

`x* = argmin Σᵢ ‖hᵢ(x) − zᵢ‖²_{Σᵢ} + ‖x − μ₀‖²_{Σ₀}` — the **prior term** is the difference. As Σ₀ → ∞ the prior's weight Σ₀⁻¹ → 0 and MAP → MLE. (Module 2 Q7: regularizers are priors — same statement.)
</details>

**Q2.** A robot has 3 poses x₁, x₂, x₃; odometry between consecutive poses; one landmark ℓ observed from x₁ and x₃; a prior on x₁. List the variable nodes and factor nodes and their connectivity.

<details><summary>Solution</summary>

Variables: x₁, x₂, x₃, ℓ (4 nodes). Factors: prior(x₁) — unary; odom(x₁,x₂), odom(x₂,x₃) — binary; obs(x₁,ℓ), obs(x₃,ℓ) — binary. Key reading: each factor touches only its variables → the Jacobian rows are sparse → `JᵀJ` sparsity mirrors the graph. The graph *is* the sparsity pattern.
</details>

**Q3.** In what precise sense is the Kalman filter a special case of MAP over this graph? Name the two structural assumptions and the operation that makes it recursive.

<details><summary>Solution</summary>

KF = MAP on a **chain** graph (Markov: each state connects only to its neighbor) with **linear-Gaussian** factors, where after each step all past states are **marginalized** out. Marginalizing a Gaussian is exact, so the KF is exactly MAP under those assumptions. EKF ≈ MAP with one linearization, never revisited — which is exactly what smoothing/graph SLAM improves on (relinearizing old states).
</details>

**Q4.** Write the residual of a BetweenFactor connecting poses `T_i, T_j` with measured relative transform `T̃_ij`. Which module built each ingredient?

<details><summary>Solution</summary>

`r = log_se3(T̃_ij⁻¹ · T_i⁻¹ · T_j) ∈ ℝ⁶` — the discrepancy between predicted and measured relative pose, mapped to the tangent space. Ingredients: `log_se3`/composition — Module 5; the Σ weighting it — Module 2; the GN solver — Module 3; `T̃_ij` itself from ICP/NDT (Module 8), VO (Track A), or preintegration (Module 7 — the IMU factor is exactly this pattern with ΔR, Δv, Δp).
</details>

**Q5.** What does marginalizing a variable do to the remaining graph, and why is it a trade-off? Which linear-algebra operation performs it?

<details><summary>Solution</summary>

The **Schur complement** (Module 5 NB07's BA trick, reused). It removes the variable but connects **all its neighbors** with a new dense factor (fill-in): eliminate a landmark seen by 10 poses and those 10 poses become mutually connected. Trade-off: smaller state, denser graph, and the new factor freezes the linearization point (can't relinearize what's gone). This is exactly what fixed-lag smoothers and VINS-Mono's marginalization manage.
</details>

**Q6.** You open a new SLAM paper. Give the four-question checklist from NB03 that turns its math into things you already know.

<details><summary>Solution</summary>

1. **What is the state?** (which variables, on which manifolds — Module 5.) 2. **What are the factors?** (each residual's `h(x) − z`, its Σ, which sensors — Modules 4–8.) 3. **How is it solved?** (GN/LM/iSAM, on-manifold updates, sparsity/Schur tricks — Modules 3, 5.) 4. **What is marginalized or windowed?** (filter vs fixed-lag vs full smoothing — this module.) If you can fill those in, you've read the paper. That's Part C of `FINAL_ASSESSMENT.md`.
</details>

**Q7.** (NB04) You run Gauss-Newton on a pose graph that contains only odometry factors. The final χ² is 0 and the trajectory hasn't moved. Is the optimizer broken? What changes when you add one loop closure?

<details><summary>Solution</summary>

It isn't broken. A chain of odometry factors has exactly as many constraints as relative DOF, so the dead-reckoned trajectory satisfies every factor exactly (χ² = 0) and there is nothing to trade off. The drift is real but **unobservable**. A loop closure adds redundancy: the loop's odometry composition and the loop measurement now disagree. Gauss-Newton spreads that disagreement over every edge in the loop, weighted by each edge's Ω. Edges with more uncertainty absorb more of the correction.
</details>

**Q8.** (NB04) Write the BetweenFactor residual and its Jacobian with respect to a right perturbation of $T_j$. Why does a single false loop closure wreck a least-squares pose graph, and what is the standard fix?

<details><summary>Solution</summary>

$r = \log(Z_{ij}^{-1}T_i^{-1}T_j)$ and $\partial r/\partial\delta_j = J_r^{-1}(r)\approx I+\tfrac12\mathrm{ad}(r)$, which is $I$ at the optimum. The Jacobian with respect to $T_i$ adds $-\mathrm{Ad}(T_j^{-1}T_i)$. A squared cost gives a wrong-but-confident edge an influence that grows quadratically with its error, so it drags the whole map. The fix is a robust kernel (Cauchy/Huber via IRLS, switchable constraints, DCS, GNC) on loop-closure edges: an edge that contradicts everything else gets weight ≈ 0. This is module 3 NB05 applied to SLAM.
</details>
