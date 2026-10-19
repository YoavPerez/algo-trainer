# Linear Algebra in Python — Real-Life Use Cases

Master the linear algebra that actually matters in engineering, ML, robotics, and graphics — implemented in Python with hands-on exercises.

## Structure

```
linear-algebra/
├── intro/          ← Background videos + getting started
├── zero-to-hero/   ← 8 notebooks: vectors → transforms → Jacobian → SVD → real cases → PCA
└── project/        ← Motion capture pose estimator (5 phases)
```

## Learning Path

1. **Start in `intro/`** — watch the 3Blue1Brown playlist, get NumPy working
2. **Work through `zero-to-hero/`** notebooks 01–08 in order — each builds on the last
3. **Complete the exercises** at the bottom of each notebook before moving on
4. **Build the project** in `project/` — phases are independent enough to work on in any order

## Must-Know Topics Covered

| Topic | Notebook |
|---|---|
| Vectors, dot product, cosine similarity | 01 |
| Linear transformations (rotate, scale, shear) | 02 |
| Transform matrix, affine transforms, 3D homogeneous coords | 03 |
| **Jacobian matrix** (derivatives, IK, backprop) | 04 |
| Eigenvalues, PCA, PageRank | 05 |
| SVD, compression, pseudoinverse | 06 |
| 3D graphics pipeline, Kalman filter, LSA, vibration modes | 07 |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn jupyter pillow pooch
```
