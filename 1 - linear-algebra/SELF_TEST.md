# Module 1 Self-Test — Linear Algebra

Take this **after finishing the notebooks, before the project**. Closed-book, pen and paper (plus NumPy to verify). Passing bar: 7/8 without peeking. Each solution is hidden — attempt first.

---

**Q1.** `a = [1, 2, 2]`, `b = [2, 0, 1]`. Compute `a·b`, `‖a‖`, and the angle between them (as a cosine). Are they orthogonal?

<details><summary>Solution</summary>

`a·b = 2 + 0 + 2 = 4`. `‖a‖ = √9 = 3`, `‖b‖ = √5`. `cos θ = 4 / (3√5) ≈ 0.596` → θ ≈ 53.4°. Not orthogonal (dot product ≠ 0).
</details>

**Q2.** Write the 2×2 matrix that rotates the plane by +90°, and apply it to `(1, 0)` and `(0, 1)`. What property do all rotation matrices share (two conditions)?

<details><summary>Solution</summary>

`R = [[0, −1], [1, 0]]`. `(1,0) → (0,1)`, `(0,1) → (−1,0)` — the columns of `R` are exactly where the basis vectors land. Properties: `RᵀR = I` (orthogonal) and `det R = +1` (no reflection).
</details>

**Q3.** Why do we use homogeneous coordinates? Write the 3×3 matrix that translates 2D points by `(3, −2)`, and explain why translation cannot be a 2×2 matrix.

<details><summary>Solution</summary>

Translation is not a linear map (it moves the origin; linear maps fix it), so it cannot be a 2×2 matrix. Appending a 1 (`(x, y, 1)`) embeds the plane at height 1 in 3D, where translation becomes a shear — a linear map:

```
T = [[1, 0, 3],
     [0, 1, −2],
     [0, 0, 1]]
```

Bonus: this is why camera matrices and SE(3) transforms are one size bigger than the space they act on.
</details>

**Q4.** For the polar→Cartesian map `x = r cos θ`, `y = r sin θ`, write the Jacobian and its determinant. What does the determinant tell you?

<details><summary>Solution</summary>

```
J = [[∂x/∂r, ∂x/∂θ],   [[cos θ, −r sin θ],
     [∂y/∂r, ∂y/∂θ]] =  [sin θ,  r cos θ]]
```

`det J = r cos²θ + r sin²θ = r`. It is the local area scaling factor — a small patch `dr dθ` maps to area `r · dr dθ` (this is why polar integrals carry an `r`). The Jacobian is the best linear approximation of the map at a point — the single most reused idea in this course.
</details>

**Q5.** `A = [[3, 1], [0, 2]]`. Find the eigenvalues and one eigenvector for each. What does an eigenvector mean geometrically?

<details><summary>Solution</summary>

Triangular matrix → eigenvalues are the diagonal: `λ₁ = 3, λ₂ = 2`. For `λ = 3`: `(A − 3I)v = 0` → `v = (1, 0)`. For `λ = 2`: `[[1, 1], [0, 0]]v = 0` → `v = (1, −1)`. An eigenvector is a direction the map does not rotate — only stretches by `λ`.
</details>

**Q6.** In the SVD `A = UΣVᵀ` used to solve overdetermined `Ax = b`: what do `U`, `Σ`, `V` each represent, and what does a singular value near zero imply about the solution?

<details><summary>Solution</summary>

`V`: orthonormal input directions; `Σ`: gain (stretch) along each; `U`: orthonormal output directions. The pseudoinverse solution is `x = V Σ⁺ Uᵀ b`, dividing by each σᵢ. A near-zero σᵢ means that input direction barely affects the output — it is nearly unobservable, and dividing by it amplifies noise catastrophically. Remedy: truncate or damp (this becomes Levenberg-Marquardt in Module 3).
</details>

**Q7.** Give the PCA recipe for N points in 3D (five steps, matrix operations only), and say which quantity tells you "this data is essentially planar."

<details><summary>Solution</summary>

1. Stack points into `X` (N×3). 2. Subtract the mean of each column. 3. Form covariance `C = XᵀX / (N−1)` (3×3). 4. Eigendecompose `C = QΛQᵀ`. 5. Principal directions = eigenvectors, sorted by eigenvalue. Data is planar when `λ₃ ≪ λ₁, λ₂` — the smallest eigenvector is then the plane normal (exactly how LiDAR normal estimation works in Module 8).
</details>

**Q8.** `A` is 5×3 with rank 2. What are the dimensions of its column space and null space? Can `Ax = b` have a solution for every `b ∈ ℝ⁵`?

<details><summary>Solution</summary>

Column space: dimension 2 (a plane in ℝ⁵). Null space: 3 − 2 = 1 (rank-nullity). No — only `b` lying in the 2D column space are reachable; for everything else you can only minimize `‖Ax − b‖` (least squares, Module 3). The 1D null space means solutions, when they exist, are non-unique.
</details>
