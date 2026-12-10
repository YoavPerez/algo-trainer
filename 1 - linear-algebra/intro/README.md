# Linear Algebra — Intro

## What is this?
Linear algebra is the backbone of modern computing: graphics, machine learning, robotics, signal processing, and more all rely on it. This section gets you up to speed on the fundamentals before diving into code.

---

## Skip Test: Should You Do This Module?

Before opening any notebook, take **`../SKIP_TEST.md`** (closed-book, ~40 min): big-picture questions, each mapped to the notebook that teaches it, plus a short from-memory coding task with a runnable check. Its decision table tells you whether to skip the module, do only specific notebooks, or start at NB01.

---

## Background Videos — Mapped to Notebooks

Watch each video **before** opening the corresponding notebook. The visual intuition makes the code click.

| Watch first | Then open |
|---|---|
| [3Blue1Brown — Vectors, what even are they?](https://www.youtube.com/watch?v=fNk_zzaMoSs) (10 min) + [3Blue1Brown — Dot products and duality](https://www.youtube.com/watch?v=LyGKycYT2v0) (14 min) + [3Blue1Brown — Linear transformations and matrices](https://www.youtube.com/watch?v=kYB8IZa5AuE) (11 min) + [3Blue1Brown — Matrix multiplication as composition](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) | `01_vectors_and_matrices.ipynb` |
| [3Blue1Brown — Linear transformations and matrices](https://www.youtube.com/watch?v=kYB8IZa5AuE) (11 min) *(re-watch if needed)* + [3Blue1Brown — The determinant](https://www.youtube.com/watch?v=Ip3X9LOh2dk) (10 min) | `02_transformations.ipynb` |
| [3Blue1Brown — Matrix multiplication as composition](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) *(re-watch if needed)* | `03_transform_matrix.ipynb` |
| [3Blue1Brown — The Jacobian matrix](https://www.youtube.com/watch?v=wCZ1VEmVjVo) (5 min) + [Khan Academy — Jacobian](https://www.youtube.com/watch?v=bohL918kXQk) (10 min) | `04_jacobian_matrix.ipynb` |
| [3Blue1Brown — Eigenvectors and eigenvalues](https://www.youtube.com/watch?v=PFDu9oVAE-g) (17 min) | `05_eigenvalues.ipynb` |
| [3Blue1Brown — Singular Value Decomposition](https://www.youtube.com/watch?v=mBcLRGuAFUk) (16 min) | `06_svd.ipynb` |
| *(no new video — synthesizes NB01–06; review any prior video you're fuzzy on)* | `07_real_life_cases.ipynb` |
| [Reducible — PCA step-by-step](https://www.youtube.com/watch?v=FgakZw6K1QQ) (22 min) + [3Blue1Brown — Change of basis](https://www.youtube.com/watch?v=P2LTAUO1TdA) (12 min) + [StatQuest — t-SNE clearly explained](https://www.youtube.com/watch?v=NEaUSP4YerM) (12 min) | `08_pca_and_dimensionality_reduction.ipynb` |

**Full playlist for binge-watching**: [3Blue1Brown — Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) — chapters 1–12 cover everything in this module visually. Highly recommended.

**For deeper rigor**: [MIT 18.06 — Gilbert Strang (Lecture 1)](https://www.youtube.com/watch?v=ZK3O402wf1c) — optional but excellent if you want the full mathematical foundation.

---

## Getting Started with Python

### Prerequisites
```bash
pip install numpy matplotlib scipy scikit-learn jupyter pillow
```

### Core library: NumPy
Everything in this repo uses NumPy for linear algebra. Key starting point:
- [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html)
- [NumPy for linear algebra — official guide](https://numpy.org/doc/stable/reference/routines.linalg.html)

---

## Key Concepts to Know Before Proceeding

| Concept | What it means in plain English |
|---|---|
| Vector | A list of numbers representing magnitude + direction |
| Matrix | A grid of numbers representing a linear transformation |
| Dot product | Measures similarity / projection between two vectors |
| Matrix multiplication | Composing two transformations |
| Determinant | How much a transformation scales area/volume |
| Inverse matrix | Undoing a transformation |
| Eigenvalues / Eigenvectors | Directions a transformation only stretches, not rotates |
| Rank | How many independent dimensions a matrix spans |

---

## Minimal Working Example

```python
import numpy as np

# Define two vectors
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Dot product
print(np.dot(a, b))  # 32

# Matrix multiplication
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)

# Inverse
print(np.linalg.inv(A))

# Eigenvalues
vals, vecs = np.linalg.eig(A)
print(vals, vecs)
```

---

## What's Next?
Once you're comfortable with the above, move to **zero-to-hero/** and work through notebooks 01–07 in order, watching the paired video before each one.
