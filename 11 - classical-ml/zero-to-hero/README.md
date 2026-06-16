# Classical ML — Zero to Hero

Work through in order. Watch the paired video before each notebook.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_logistic_regression_and_regularization.ipynb` | Binary + multiclass classification, L1/L2, feature importance | sklearn, numpy |
| `02_decision_trees_and_ensembles.ipynb` | Decision trees, random forests, gradient boosting (XGBoost) | sklearn, xgboost |
| `03_model_selection_and_cross_validation.ipynb` | k-fold CV, GridSearchCV, ROC/AUC, calibration | sklearn |
| `04_svms_and_kernels.ipynb` | Max-margin classifier, RBF kernel, support vectors | sklearn |

## Dependency Graph

```
01 (logistic regression — classification basics)
 └→ 02 (tree-based models — nonlinear classifiers)
      └→ 03 (model selection — how to compare any two models fairly)
           └→ 04 (SVMs — geometric view of classification)
                └→ project/ (combine everything on a real problem)
```

## Key Exercises (do not skip)

- **Notebook 01**: Implement logistic regression gradient descent from scratch (no sklearn). Verify against sklearn's output.
- **Notebook 02**: Plot the feature importances of a random forest on a dataset where you know the true signal features. Verify it recovers them.
- **Notebook 03**: Demonstrate that test-set accuracy is an optimistic estimate of generalization when you tune hyperparameters on it. Use a 3-way train/val/test split to fix this.
- **Notebook 04**: Visualize the decision boundary of an RBF-SVM on a 2D non-linearly-separable dataset. Show how `C` and `gamma` control overfitting.
