# Project: Fault Detection in Industrial Sensor Data

**Build a machine learning pipeline that classifies the operating state of a machine from multivariate time-series sensor readings — distinguishing normal operation from three failure modes.**

This is a real problem in predictive maintenance, robotics, and IoT. It exercises every concept from this module in a realistic workflow where the data is messy, the classes are imbalanced, and the cost of different error types is asymmetric.

---

## What You're Building

A system that takes a window of sensor readings (vibration, temperature, current draw) and classifies it as one of:
- `0` — Normal operation
- `1` — Bearing wear (gradual, subtle signal)
- `2` — Overheating (clear but delayed signal)
- `3` — Electrical fault (intermittent, noisy signal)

Input: 20-timestep window of 4 sensor channels → 80-dimensional feature vector (after feature extraction)  
Output: fault class + confidence + explanation (which features drove the prediction)

---

## Dataset

Use the [NASA Bearing Dataset](https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset) (free download) or generate synthetic data with the starter code below.

**Synthetic data generator** (recommended for first attempt — you control the ground truth):

```python
import numpy as np
from sklearn.preprocessing import StandardScaler

def generate_fault_dataset(n_samples=2000, window=20, seed=42):
    """
    Generate multivariate sensor data with 4 fault classes.

    Deliberately realistic-hard: classes are IMBALANCED (normal dominates, electrical
    faults are rare) and OVERLAPPING (per-sample fault `severity` scales the distinctive
    signal, so many early/subtle faults sit close to normal).
    Raw windows give ~0.77 macro-F1; good feature engineering lifts that to ~0.88 — so the
    feature-engineering, model-comparison, tuning, and cost-sensitive phases all matter.

    Channels:
        0: vibration (g)
        1: temperature (°C, normalized)
        2: current draw (A, normalized)
        3: acoustic emission (normalized)

    Returns X: (n_samples, window * 4), y: (n_samples,)
    """
    rng = np.random.default_rng(seed)
    proportions = [0.50, 0.22, 0.18, 0.10]                # imbalanced (normal-dominant)
    counts = [int(round(n_samples * p)) for p in proportions[:-1]]
    counts.append(n_samples - sum(counts))               # last class takes the remainder,
    X_list, y_list = [], []                              # so the counts sum to n_samples exactly

    for label, n_cls in enumerate(counts):
        for _ in range(n_cls):
            t = np.linspace(0, 1, window)
            sev = rng.uniform(0.2, 1.0)   # fault severity: many samples are subtle/early

            # Shared, noisier baseline so the classes overlap
            vib   = 0.3 * np.sin(2*np.pi*5*t) + rng.standard_normal(window)*0.10
            temp  = 0.50 + rng.standard_normal(window)*0.04
            curr  = 0.60 + rng.standard_normal(window)*0.05
            acous = 0.12 + rng.standard_normal(window)*0.04

            if label == 1:      # Bearing wear — weak high-freq vibration, slight temp/acoustic rise
                vib   += sev * 0.18 * np.sin(2*np.pi*23*t)
                temp  += sev * 0.04 * t
                acous += sev * 0.06 * t
            elif label == 2:    # Overheating — temp up, current down (subtle; overlaps normal)
                temp  += sev * 0.15 * t + sev * 0.06
                curr  -= sev * 0.06 * t
            elif label == 3:    # Electrical fault — intermittent current/acoustic spikes (1–3 per window)
                n_spikes = rng.integers(1, 4)   # always >=1 spike, so a fault window is never identical to Normal
                sp = rng.choice(window, size=n_spikes, replace=False)
                curr[sp]  += sev * rng.uniform(0.25, 0.7, n_spikes)
                acous[sp] += sev * 0.15
            # label == 0: Normal — baseline only

            X_list.append(np.column_stack([vib, temp, curr, acous]).flatten())
            y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]

X, y = generate_fault_dataset(n_samples=2000)
print(f'X shape: {X.shape}, class counts: {np.bincount(y)}')  # imbalanced, e.g. [1000 440 360 200]
```

---

## Project Phases

> **What this project uses that Module 11's notebooks don't cover.** The M11 notebooks teach the *models* (logistic regression, trees, random forest, gradient boosting, SVM) and *model selection* (CV, `GridSearchCV`) on ready-made feature matrices. This project adds several things you'll have to bring from elsewhere or pick up here: (1) **statistical + FFT feature extraction** from raw signals — the statistical moments lean on the statistics module (mean/variance/RMS), but **FFT/spectral features are taught nowhere in this course**; implement them here with `np.fft.rfft`; (2) **`f1_score` / `classification_report` / `confusion_matrix`** and `cross_val_score(..., scoring='f1_macro')` — the notebooks only ever use `accuracy_score`; (3) **`StratifiedKFold`** (NB03 shows plain `KFold`); (4) **cost-sensitive evaluation** (a cost matrix — not taught anywhere); (5) **`joblib.dump`** for model persistence. Also, "gradient boosting (XGBoost)" in Phase 3 — NB02 teaches sklearn's `GradientBoostingClassifier`; if you `import xgboost` you're using an untaught library (fine, but know it's a substitution, and sklearn's version is a valid choice).

### Phase 1: EDA and Feature Engineering
**Goal**: Don't feed raw sensor windows to a classifier. Extract features that capture what's physically meaningful.

Key tasks:
- Visualize one window from each class across all 4 channels. What distinguishes them visually?
- Extract per-channel statistical features: mean, std, min, max, RMS, peak-to-peak, kurtosis, skewness
- Extract frequency-domain features: dominant frequency (FFT peak), spectral energy in 3 bands
- Build a final feature matrix `X_feat` of shape `(n_samples, n_features)` — document each feature

Key questions:
- Which features separate the classes best? (plot pairwise scatter plots or a feature importance ranking from a quick tree fit)
- Are any feature pairs highly correlated? Should you remove them?

Deliverables:
- Feature extraction function `extract_features(X_raw)` → `X_feat`
- Pair plot or heatmap of top 8 features, colored by class
- Feature correlation matrix

---

### Phase 2: Baseline Classifier
**Goal**: Establish a quick, honest baseline before doing any tuning.

Requirements:
- Train a logistic regression on `X_feat` with default hyperparameters
- Use 5-fold stratified cross-validation (not a single train/test split)
- Report: accuracy, per-class precision/recall/F1, confusion matrix

Key questions:
- Which fault class is hardest to detect? Which is easiest?
- Is the model confusing normal operation with any fault class? (False negatives are dangerous here)
- What is the class imbalance? Do you need to weight the loss?

Deliverables:
- CV accuracy and per-class F1 table
- Confusion matrix heatmap

---

### Phase 3: Model Comparison
**Goal**: Systematically compare multiple algorithms on the same evaluation protocol.

Train and evaluate (all with the same 5-fold CV):
1. Logistic regression (baseline from Phase 2)
2. Decision tree (no depth limit vs. depth=5)
3. Random forest (100 trees)
4. Gradient boosting (XGBoost)

For each model, report:
- Mean CV accuracy ± std
- CV F1-macro ± std
- Training time
- Inference time per sample

Key questions:
- Does the ensemble outperform logistic regression by a meaningful margin?
- Where does the decision tree overfit relative to the random forest?
- Is there a model that is both accurate and fast enough to run in real time (< 1ms per sample)?

Deliverables:
- Comparison table: model, CV accuracy, CV F1-macro, train time, inference time
- Learning curves (training size vs. CV accuracy) for the best model

---

### Phase 4: Hyperparameter Tuning
**Goal**: Tune the best model from Phase 3 properly, without leaking information.

Requirements:
- Hold out a final test set (20%) before any tuning begins — do not touch it until Phase 5
- Use `GridSearchCV` or `RandomizedSearchCV` on the remaining 80% for tuning
- Tune at least 3 hyperparameters of your best model
- Report the best hyperparameters and the CV score they achieved

Key questions:
- How much does tuning improve over defaults?
- Does the improvement look suspiciously large? (If yes, you may be overfitting the validation set)

Deliverables:
- Hyperparameter search results table (top 10 configurations)
- Best model object saved with `joblib.dump`

---

### Phase 5: Final Evaluation and Explainability
**Goal**: Report honest performance on held-out test data. Explain what the model learned.

Requirements:
- Evaluate the tuned model on the held-out test set (first and only time)
- Report: accuracy, confusion matrix, per-class precision/recall/F1
- Build a **cost-sensitive evaluation**: define a cost matrix where a missed fault (false negative) costs 10× more than a false alarm. Report the total cost for your model vs. a naive baseline.
- Feature importance: plot the top 15 most important features (use `model.feature_importances_` or permutation importance)

Key questions:
- Did your test accuracy match your CV accuracy? If not, why?
- Which features matter most? Do they match your physical intuition from Phase 1?
- Would you deploy this model? What would you want before doing so?

Deliverables:
- Final confusion matrix on test set
- Cost-sensitive performance comparison (your model vs. predict-all-normal baseline)
- Feature importance bar chart with feature names

---

## Evaluation Checklist

- [ ] Phase 1: `extract_features` produces ≥ 20 named features; pair plot shows separable clusters for at least 2 classes
- [ ] Phase 2: Baseline CV F1-macro > 0.75 on synthetic data; confusion matrix shows where it fails
- [ ] Phase 3: Comparison table has ≥ 4 models; inference time measured; learning curves plotted
- [ ] Phase 4: Test set not touched until Phase 5; tuning improves on defaults; best model saved to disk
- [ ] Phase 5: Cost-sensitive metric reported; feature importance matches physical intuition
- [ ] Bonus: Apply to the NASA Bearing Dataset (real data) and compare your synthetic-trained model to one trained on real data

---

## Connection to Prior and Upcoming Modules

| This project | Connects to |
|---|---|
| Feature extraction (mean, std, RMS, FFT) | Statistics module: expectation, variance, spectral analysis |
| Regularization in logistic regression | Statistics NB 07: regularization as a prior |
| Cross-validation and bias-variance | Statistics NB 05: error analysis |
| Model comparison and F1 | Statistics NB 05: evaluation metrics |
| Sensor data and fault states | Kalman filter module: estimating hidden state from noisy observations |
