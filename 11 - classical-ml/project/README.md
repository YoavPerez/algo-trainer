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
    
    Channels:
        0: vibration (g)
        1: temperature (°C, normalized)
        2: current draw (A, normalized)
        3: acoustic emission (normalized)
    
    Returns X: (n_samples, window * 4), y: (n_samples,)
    """
    np.random.seed(seed)
    X_list, y_list = [], []
    
    samples_per_class = n_samples // 4
    
    for label in range(4):
        for _ in range(samples_per_class):
            t = np.linspace(0, 1, window)
            
            if label == 0:  # Normal
                vib   = 0.3 * np.sin(2*np.pi*5*t) + np.random.randn(window)*0.05
                temp  = 0.5 + np.random.randn(window)*0.02
                curr  = 0.6 + np.random.randn(window)*0.03
                acous = 0.1 + np.random.randn(window)*0.02
                
            elif label == 1:  # Bearing wear — elevated vibration, slight temp rise
                vib   = 0.3*np.sin(2*np.pi*5*t) + 0.4*np.sin(2*np.pi*23*t) + np.random.randn(window)*0.08
                temp  = 0.55 + 0.05*t + np.random.randn(window)*0.03
                curr  = 0.62 + np.random.randn(window)*0.04
                acous = 0.2 + 0.1*t + np.random.randn(window)*0.05
                
            elif label == 2:  # Overheating — normal vibration, high temp, low current
                vib   = 0.3*np.sin(2*np.pi*5*t) + np.random.randn(window)*0.05
                temp  = 0.85 + 0.1*t + np.random.randn(window)*0.04
                curr  = 0.45 - 0.05*t + np.random.randn(window)*0.03
                acous = 0.12 + np.random.randn(window)*0.03
                
            else:  # label == 3: Electrical fault — intermittent current spikes
                vib   = 0.3*np.sin(2*np.pi*5*t) + np.random.randn(window)*0.06
                temp  = 0.52 + np.random.randn(window)*0.03
                spike_times = np.random.choice(window, size=3, replace=False)
                curr  = 0.6 + np.random.randn(window)*0.04
                curr[spike_times] += np.random.uniform(0.5, 1.2, 3)
                acous = 0.15 + np.random.randn(window)*0.04
                acous[spike_times] += 0.3
            
            sample = np.column_stack([vib, temp, curr, acous]).flatten()
            X_list.append(sample)
            y_list.append(label)
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Shuffle
    idx = np.random.permutation(len(y))
    return X[idx], y[idx]

X, y = generate_fault_dataset(n_samples=2000)
print(f'X shape: {X.shape}, class counts: {np.bincount(y)}')
```

---

## Project Phases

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
