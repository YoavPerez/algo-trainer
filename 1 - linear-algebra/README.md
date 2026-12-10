# Linear Algebra in Python — Real-Life Use Cases

Master the linear algebra that actually matters in engineering, ML, robotics, and graphics — implemented in Python with hands-on exercises.

## Structure

```
linear-algebra/
├── intro/          ← Background videos + getting started
├── zero-to-hero/   ← 8 notebooks: vectors → transforms → Jacobian → SVD → real cases → PCA
└── project/        ← Motion capture pose estimator (5 phases)
```

## How to Work This Module

*Core · weeks 1–2*

1. **`SKIP_TEST.md`** (~40 min, closed book) — its decision table says which notebooks you may skip.
2. **`intro/`** — watch the video paired with each notebook before opening it.
3. **`zero-to-hero/`** NB01–08, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
4. **`SELF_TEST.md`** — closed book; below its passing bar, redo the weak notebook.
5. **`project/`** *(optional)* — motion-capture pose estimator. Extra practice; skip it if you are behind schedule.

## Must-Know Topics Covered

| Topic | Notebook |
|---|---|
| Vectors, dot product, cosine similarity | 01 |
| Linear transformations (rotate, scale, shear) | 02 |
| Transform matrix, affine transforms, 3D homogeneous coords | 03 |
| **Jacobian matrix** (derivatives, IK, backprop) | 04 |
| Eigenvalues, PCA, PageRank | 05 |
| SVD, compression, pseudoinverse | 06 |
| 3D graphics pipeline, rigid alignment (Kabsch/SVD), plane fitting, vibration modes | 07 |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn jupyter pillow pooch
```
