# Statistics for AI — Foundations

The statistical literacy you need before touching ML, DL, or classic least squares. Not a full statistics course — every topic is chosen because it directly underpins something in AI.

## Structure

```
statistics-for-ai/
├── intro/          ← Background videos + core vocabulary
├── zero-to-hero/   ← 8 notebooks: probability → normal dist → partial derivatives → MLE → error analysis → covariance → statistical ML → probabilistic ML
└── project/        ← Sensor calibration system with full uncertainty quantification
```

## Learning Path

1. **`intro/`** — vocabulary, videos, and a sanity-check code cell
2. **`zero-to-hero/`** notebooks 01–08 in order
3. **`project/`** — apply everything to a realistic estimation problem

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
