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

## How to Work This Module

*Track F — Classical ML (optional)*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip.
2. **`intro/`** — videos paired with each notebook.
3. **`zero-to-hero/`** NB01–04, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
4. **`SELF_TEST.md`** — closed book.
5. **`project/`** — fault detection in sensor data.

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
