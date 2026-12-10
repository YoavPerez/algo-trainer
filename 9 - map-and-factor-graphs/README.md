# Capstone: MAP Estimation and Factor Graphs

> **When to read this**: last — after the core and your chosen advanced tracks. Read before your first research paper that uses GTSAM, g2o, Ceres, or any factor-graph-based SLAM system (ORB-SLAM3, LIO-SAM, VINS-Mono, OKVIS, etc.). The final assessment (`FINAL_ASSESSMENT.md` at the repo root) is taken after this module.

---

## The Gap This Fills

The main course teaches two estimation frameworks:

| Framework | Where in course | Limitation |
|---|---|---|
| Kalman filter (recursive Bayesian) | Module 6 | Markov — forgets history; hard to re-linearize old states |
| Bundle adjustment (batch least squares) | Modules 3, 5 | Batch — scales poorly with trajectory length |

Every modern SLAM paper uses a third framework that unifies and generalizes both: **Maximum A Posteriori (MAP) estimation over a factor graph**. The Kalman filter and bundle adjustment are special cases of it. Once you see this, papers that previously looked like a different world become readable.

---

## Structure

```
9 - map-and-factor-graphs/
├── intro/          ← The unifying picture; key notation used in papers
└── zero-to-hero/   ← 4 notebooks: MAP estimation → factor graphs → reading GTSAM papers → SE(3) pose-graph SLAM
```

No project — this capstone is conceptual. The "project" is your first research paper: the paper-mapping exercise in NB03 doubles as Part C of the final assessment (see `FINAL_ASSESSMENT.md`).

## How to Work This Module

*Capstone — always last*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip.
2. **`intro/`** — the unifying picture and the notation papers use.
3. **`zero-to-hero/`** NB01–04, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
4. **`SELF_TEST.md`** — closed book.
5. **`FINAL_ASSESSMENT.md`** (repo root) — Part A core exam, Part B for each track you did, Part C paper defense.

---

## What You Will Be Able to Do After This

- Read a GTSAM/g2o/Ceres paper and map its notation to math you already know
- Understand what a "prior factor," "between factor," and "IMU factor" are in terms of probability and least squares
- See why the Kalman filter is a special case of MAP (linear Gaussian, Markov graph)
- See why bundle adjustment is a special case of MAP (batch, no marginalization)
- Understand what marginalization does and why it creates fill-in (the Schur complement you saw in module 5, NB07)
