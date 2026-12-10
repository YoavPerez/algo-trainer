# Classical ML — Intro

## Where This Fits

You've already seen linear regression (statistics NB 06–07) and regularization (ridge, lasso). Classical ML extends that foundation:

| You already know | This module adds |
|---|---|
| Linear regression (`y = Xw`) | Logistic regression (binary/multiclass output) |
| Bias-variance tradeoff | Cross-validation and model selection workflows |
| Regularization as a prior | Hyperparameter tuning (which λ to actually use?) |
| Least squares geometry | SVM margin geometry (related but different objective) |

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Background Videos — Mapped to Notebooks

| Watch first | Then open |
|---|---|
| [StatQuest — Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) (9 min) + [Regularization](https://www.youtube.com/watch?v=Q81RR3yKn30) (7 min) | `01_logistic_regression_and_regularization.ipynb` |
| [StatQuest — Decision Trees](https://www.youtube.com/watch?v=7VeUPuFGJHk) (18 min) + [Random Forests](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) (10 min) + [XGBoost](https://www.youtube.com/watch?v=OtD8wVaFm6E) (25 min) | `02_decision_trees_and_ensembles.ipynb` |
| [StatQuest — Cross-validation](https://www.youtube.com/watch?v=fSytzGwwBVw) (6 min) + [Confusion Matrix + ROC/AUC](https://www.youtube.com/watch?v=4jRBRDbJemM) (16 min) | `03_model_selection_and_cross_validation.ipynb` |
| [StatQuest — Support Vector Machines](https://www.youtube.com/watch?v=efR1C6CvhmE) (20 min) + [The Kernel Trick](https://www.youtube.com/watch?v=Q7vT0--5VII) (6 min) | `04_svms_and_kernels.ipynb` |

**For a broader view**: [fast.ai — Practical Deep Learning for Coders, Lesson 6](https://course.fast.ai/) covers random forests and gradient boosting from a practitioner perspective. Recommended after notebook 02.

---

## The sklearn Mental Model

All sklearn estimators follow the same interface:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(C=1.0)  # 1. instantiate with hyperparameters
model.fit(X_train, y_train)        # 2. train
y_pred = model.predict(X_test)     # 3. predict
score = model.score(X_test, y_test) # 4. evaluate
```

This pattern holds for every algorithm in this module. The only thing that changes is the class name and hyperparameters.

---

## When to Use Which Algorithm

| Algorithm | Use when | Avoid when |
|---|---|---|
| Logistic regression | Baseline; need feature importance; sparse data | Strong nonlinearity in the data |
| Random forest | Mixed feature types; fast to tune; robust to outliers | Need interpretability; very high-dim sparse |
| Gradient boosting (XGBoost) | Tabular data competitions; need high accuracy | Small dataset (overfits); slow to tune |
| SVM | Small/medium dataset; clear margin structure; kernel trick useful | Large dataset (slow); need probability outputs |

**Default workflow**: try logistic regression first (establishes a linear baseline), then random forest (handles nonlinearity), then gradient boosting (squeezes out remaining accuracy). Only use SVM if the first two fail and the dataset is small.

---

## Sanity Check

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import numpy as np

X, y = make_classification(n_samples=500, n_features=10, random_state=42)
model = LogisticRegression()
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f'CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}')
```

If this runs, move to `zero-to-hero/`.
