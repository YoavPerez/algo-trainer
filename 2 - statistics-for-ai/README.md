# Statistics for AI — Foundations

The statistical literacy you need before touching ML, DL, or classic least squares. Not a full statistics course — every topic is chosen because it directly underpins something in AI.

## Structure

```
statistics-for-ai/
├── intro/          ← Background videos + core vocabulary
├── zero-to-hero/   ← 8 notebooks: probability → normal dist → partial derivatives → MLE → error analysis → covariance → statistical ML → probabilistic ML
└── project/        ← Sensor calibration system with full uncertainty quantification
```

## How to Work This Module

*Core · weeks 3–4*

1. **`SKIP_TEST.md`** (~40 min, closed book) — its decision table says which notebooks you may skip.
2. **`intro/`** — watch the video paired with each notebook before opening it.
3. **`zero-to-hero/`** NB01–08, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
4. **`SELF_TEST.md`** — closed book; below its passing bar, redo the weak notebook.
5. **`project/`** *(optional)* — sensor calibration with uncertainty quantification. Extra practice; skip it if you are behind schedule.

## Topics Covered

| Topic | Notebook | Why it matters for AI |
|---|---|---|
| Probability, expectation, variance | 01 | Loss functions, stochastic gradients |
| Normal distribution, CLT | 02 | Noise models, weight initialization, GLMs |
| Partial derivatives, gradient, chain rule | 03 | Backpropagation |
| Maximum Likelihood Estimation | 04 | Cross-entropy loss = negative log-likelihood |
| Error analysis, bias-variance, confidence intervals | 05 | Model evaluation, overfitting diagnosis |
| Variance, covariance matrix, uncertainty ellipses | 06 | Kalman filter, MAP estimation, sensor fusion |
| Statistical view of ML | 07 | Regularization as priors, loss as likelihood |
| Probabilistic ML — priors, posteriors, Bayesian thinking | 08 | MAP estimation (Module 9), probabilistic robotics |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn jupyter
```
