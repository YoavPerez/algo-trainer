# Statistics for AI — Zero to Hero

## Notebooks

| # | Notebook | Core concept | AI payoff |
|---|---|---|---|
| 01 | `01_probability_and_distributions.ipynb` | Sample spaces, PMF/PDF, expectation, variance | Thinking about data as random variables |
| 02 | `02_normal_distribution.ipynb` | Gaussian PDF/CDF, CLT, multivariate normal | Noise models, weight init, Gaussian assumptions |
| 03 | `03_partial_derivatives_and_gradients.ipynb` | ∂f/∂x, gradient, chain rule, computational graphs | Backpropagation from first principles |
| 04 | `04_maximum_likelihood.ipynb` | Likelihood, log-likelihood, MLE derivations | Cross-entropy = negative log-likelihood |
| 05 | `05_error_analysis.ipynb` | Bias, variance, MSE, CI, scalar error propagation | Model evaluation and debugging |
| 06 | `06_variance_covariance_matrix.ipynb` | Σ matrix, ellipses, PCA, sensor fusion, portfolio risk | Foundation for KF (P matrix) and LS (pcov) |
| 07 | `07_statistical_view_of_ml.ipynb` | Loss = NLL, regularization = prior, MAP | Unifying statistics and ML training |
| 08 | `08_probabilistic_ml.ipynb` | Bayesian inference, posterior, predictive distributions | Foundation for MAP estimation (Module 9) |

> **Least squares and optimization theory** are covered in Module 3 (with full derivations from scratch). This module gives you the statistical *why*; Module 3 gives you the algorithmic *how*.

---

## Advanced Videos

- **[StatQuest — Linear Regression](https://www.youtube.com/watch?v=nk2CQITm_eo)** — visual + mathematical walkthrough
- **[StatQuest — Ridge/Lasso Regression](https://www.youtube.com/watch?v=Q81RR3yKn30)** — regularization as bias-variance tradeoff
- **[Andrej Karpathy — Backpropagation from scratch (micrograd)](https://www.youtube.com/watch?v=VMj-3S1tku0)** — watch after notebook 03, the canonical resource
- **[3Blue1Brown — But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk)** — watch after notebook 04

## Online Best Practices

- [Probabilistic ML — Kevin Murphy (free online)](https://probml.github.io/pml-book/) — the reference for statistical ML
- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) — derivatives of matrix expressions (bookmark this)
- [Chris Olah — Visual information theory](https://colah.github.io/posts/2015-09-Visual-Information/) — entropy, cross-entropy, KL divergence explained visually
- [scikit-learn docs — Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) — standard practice for error metrics

---

## Key Exercises (do not skip)

- **Notebook 02**: Derive the formula for the sum of two independent Gaussian random variables. Verify empirically.
- **Notebook 03**: Derive the gradient of MSE loss `L = ||Ax - b||^2` with respect to `x` by hand. Verify with finite differences.
- **Notebook 04**: Derive the MLE estimator for the mean and variance of a Gaussian from scratch. Show the algebra.
- **Notebook 05**: Demonstrate the bias-variance tradeoff by fitting polynomials of degree 1–15 to noisy data. Plot training vs test error.
- **Notebook 06**: Compute the covariance matrix of stock returns. Verify the minimum-variance portfolio formula and confirm fused sensor uncertainty is always smaller than either individual sensor.
- **Notebook 07**: Show that cross-entropy loss is negative log-likelihood under a Bernoulli model. Derive ridge regression as MAP with a Gaussian prior.
