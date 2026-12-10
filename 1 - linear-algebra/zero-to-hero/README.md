# Linear Algebra — Zero to Hero

Work through the notebooks and resources below in order. Each notebook has exercises at the bottom.

---

## Advanced Videos

1. **[3Blue1Brown — Essence of Linear Algebra ch. 8–15](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)**
   Cross products, change of basis, eigenvectors, abstract vector spaces.

2. **[MIT 18.06 Full Course — Gilbert Strang](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/video_galleries/video-lectures/)**
   The gold standard for rigorous linear algebra. Focus on lectures 1–16.

3. **[Jacobian Matrix explained — visual](https://www.youtube.com/watch?v=bohL918kXQk)**
   Intuition before the notebook.

4. **[Linear transformations for ML — fast.ai](https://www.youtube.com/watch?v=kZA9_N-e5YQ)**
   Applied perspective: how neural networks use matrix ops.

---

## Online Tutorials / Best Practices

- [Computational Linear Algebra — fast.ai](https://github.com/fastai/numerical-linear-algebra) — production-grade numerical methods in Python
- [Linear Algebra for ML — deeplearning.ai notes](https://www.deeplearning.ai/courses/mathematics-for-machine-learning-and-data-science-specialization/)
- [SciPy linalg docs](https://docs.scipy.org/doc/scipy/reference/linalg.html) — when to use SciPy over NumPy
- [Numerical stability best practices](https://nhigham.com/2022/01/25/what-is-numerical-stability/) — avoid silent precision bugs

---

## Notebooks (work through in order)

| # | Notebook | Topics |
|---|---|---|
| 1 | `01_vectors_and_matrices.ipynb` | Vector ops, matrix ops, broadcasting |
| 2 | `02_transformations.ipynb` | Linear maps, rotation, scaling, shear, homogeneous coords |
| 3 | `03_transform_matrix.ipynb` | Composing transforms, 2D/3D graphics transforms, affine transforms |
| 4 | `04_jacobian_matrix.ipynb` | Partial-derivative primer, Jacobian as local linearization, IK, change of variables |
| 5 | `05_eigenvalues.ipynb` | PCA, graph Laplacian, stability analysis |
| 6 | `06_svd.ipynb` | SVD for compression, pseudoinverse, low-rank approximation |
| 7 | `07_real_life_cases.ipynb` | End-to-end: graphics pipeline, rigid alignment via SVD, plane fitting, vibration modes |
| 8 | `08_pca_and_dimensionality_reduction.ipynb` | PCA from first principles, SVD connection, choosing k, t-SNE/UMAP limits |

---

## Exercises Summary

Each notebook ends with exercises. Key ones to not skip:
- **Notebook 2**: Implement a 2D rotation matrix from scratch, verify with a unit vector.
- **Notebook 3**: Compose scale + rotate + translate into a single 3×3 affine matrix.
- **Notebook 4**: Compute the Jacobian of a 2D robot arm forward kinematics by hand, then verify with NumPy.
- **Notebook 5**: Run PCA on a real dataset (e.g., iris), explain variance retained per component.
- **Notebook 6**: Compress a grayscale image to 10% of its singular values and measure quality loss.
