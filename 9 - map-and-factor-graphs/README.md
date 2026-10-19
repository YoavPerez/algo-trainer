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

---

## What You Will Be Able to Do After This

- Read a GTSAM/g2o/Ceres paper and map its notation to math you already know
- Understand what a "prior factor," "between factor," and "IMU factor" are in terms of probability and least squares
- See why the Kalman filter is a special case of MAP (linear Gaussian, Markov graph)
- See why bundle adjustment is a special case of MAP (batch, no marginalization)
- Understand what marginalization does and why it creates fill-in (the Schur complement you saw in module 5, NB07)
