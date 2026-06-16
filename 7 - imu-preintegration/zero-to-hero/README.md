# IMU Preintegration — Zero to Hero

Work through in order. Read the corresponding section of Forster et al. (2017) before each notebook.

| Notebook | Paper section | Topic |
|---|---|---|
| `01_imu_noise_model.ipynb` | Sec. II (background) | Two-process IMU noise, bias state augmentation, Q matrix derivation from sensor physics |
| `02_allan_variance.ipynb` | Sec. II (background) | Allan variance analysis, extracting σ_a and σ_b from static IMU data |
| `03_naive_integration_failure.ipynb` | Sec. II | Euler vs. SO(3) rotation integration; the re-integration cost problem |
| `04_preintegration_on_so3.ipynb` | Sec. III | ΔR, Δv, Δp definitions; integration on the manifold; residual formulation |
| `05_covariance_propagation.ipynb` | Sec. IV | Φ matrix; propagating Σ through IMU integration; connection to σ_a, σ_b |
| `06_bias_correction.ipynb` | Sec. V | First-order bias update; Jacobians w.r.t. bias; when re-integration is needed |

> **Start here if you finished Module 6**: NB01 and NB02 give you the IMU noise model you need before preintegration makes sense. The σ_a and σ_b you extract in NB02 feed directly into the covariance matrix in NB05.

## Dependency Graph

```
01 (IMU noise model — two-process noise, bias random walk)
 └→ 02 (Allan variance — measure your IMU's actual noise parameters)
      └→ 03 (understand what's wrong with naive integration)
           └→ 04 (implement correct preintegration on SO(3))
                └→ 05 (add covariance — make it a proper probabilistic measurement)
                     └→ 06 (add bias correction — make it useful in an optimizer)
                          └→ project/ (apply to real data)
```

## Mathematical Summary

Between keyframes $i$ and $j$ with $K$ IMU samples:

**Preintegrated measurements** (computed once, before any optimization):

$$\Delta R_{ij} = \prod_{k=i}^{j-1} \exp\!\left([\tilde{\omega}_k - \hat{b}_g]_\times \Delta t\right) \in SO(3)$$

$$\Delta v_{ij} = \sum_{k=i}^{j-1} \Delta R_{ik} \left(\tilde{a}_k - \hat{b}_a\right) \Delta t \in \mathbb{R}^3$$

$$\Delta p_{ij} = \sum_{k=i}^{j-1} \left[\Delta v_{ik} \Delta t + \frac{1}{2} \Delta R_{ik} \left(\tilde{a}_k - \hat{b}_a\right) \Delta t^2\right] \in \mathbb{R}^3$$

**IMU factor residual** (evaluated at each optimizer iteration in O(1)):

$$r_{\Delta R} = \log\!\left(\Delta \tilde{R}_{ij}^T R_i^T R_j\right)$$
$$r_{\Delta v} = R_i^T(v_j - v_i - g \Delta t_{ij}) - \Delta \tilde{v}_{ij}$$
$$r_{\Delta p} = R_i^T(p_j - p_i - v_i \Delta t_{ij} - \frac{1}{2}g\Delta t_{ij}^2) - \Delta \tilde{p}_{ij}$$

**Bias correction** (first-order, avoids re-integration when $\hat{b}$ changes by $\delta b$):

$$\Delta \tilde{R}_{ij}^{\text{new}} \approx \Delta \tilde{R}_{ij} \cdot \exp\!\left(\frac{\partial \Delta R_{ij}}{\partial b_g} \delta b_g\right)$$

## Key Exercises (do not skip)

- **NB 01**: Measure integration error as a function of step count for both methods. Show the SO(3) method error stays at machine precision while Euler's grows.
- **NB 02**: Implement full $(\Delta R, \Delta v, \Delta p)$ preintegration. Verify by comparing to directly computing $R_j^{-1}R_i$, $v_j - v_i$, etc. from known states.
- **NB 03**: Verify your covariance matrix: generate 1000 random IMU noise realizations, compute the sample covariance of the preintegrated outputs, and compare to your analytical $\Sigma$.
- **NB 04**: Perturb the bias by $\delta b$ and compare (a) re-integrating from scratch, (b) the first-order correction. Show they agree for small $\delta b$ and diverge for large ones. Find the threshold.
