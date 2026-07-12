# Track F: Classical Machine Learning

> **Note for 3D imaging / SLAM researchers**: This track is optional and off the SLAM path — the core plus Tracks A–D are self-contained for your domain. Come here if you need to build a classifier for a downstream task (object detection post-processing, place recognition, loop closure detection) or if you're curious about the statistical ML foundations underlying things like random forest-based loop detectors or SVM-based outlier classifiers.

The bridge between statistical foundations and deep learning. These algorithms are still the right tool in most real engineering contexts: they're interpretable, data-efficient, and fast to train. Understanding them deeply also makes you a better deep learning practitioner — you'll recognize when a neural network is just doing logistic regression with extra steps.

## Structure

```
11 - classical-ml/
├── intro/          ← Background videos + sklearn quickstart
├── zero-to-hero/   ← 4 notebooks: logistic regression → trees → model selection → SVMs
└── project/        ← Fault detection in industrial sensor data
```

## Learning Path

1. **`intro/`** — videos and the sklearn mental model
2. **`zero-to-hero/`** notebooks 01–04 in order
3. **`project/`** — a realistic classification + evaluation workflow

## Topics Covered

| Topic | Notebook | Why it matters |
|---|---|---|
| Logistic regression, L1/L2 regularization | 01 | Linear classifier; cross-entropy loss; feature weights |
| Decision trees, random forests, gradient boosting | 02 | Non-parametric; handles mixed data; XGBoost in production |
| Cross-validation, hyperparameter tuning, metrics | 03 | The right way to evaluate any model |
| SVMs, kernels, margin geometry | 04 | Connects linear algebra (max-margin) to nonlinear models |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn jupyter xgboost
```
