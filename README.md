# Course Overview

**Goal**: Go from math foundations to reading and implementing modern SLAM papers — in **6–7 months**.

The course has two phases:

1. **Core Foundations** (required, ~2 months) — the math every track depends on. Done in order, no skipping (except via fast-track).
2. **Advanced Tracks** (4–5 months) — a menu of self-contained specializations. Pick 2–3 based on where you're headed; every track assumes only the core.

**Pace assumption**: ~10–14 hours/week. If you have less, stretch the calendar — don't skip notebooks.

---

## Phase 1 — Core Foundations (Weeks 1–9)

| Weeks | Module | Notebooks | Gate |
|-------|--------|-----------|------|
| 1–2 | 1 — Linear Algebra | 8 | Fast-track: 3 diagnostic questions in `intro/README.md` — pass and jump to NB05 |
| 3–4 | 2 — Statistics for AI | 8 | Fast-track available in `intro/README.md` |
| 5–6 | 3 — Least Squares + **camera calibration project** | 7 | `CHECKPOINT.md` must pass |
| 7 | 4 — 3D Geometry | 4 | — |
| 8–9 | 5 — Lie Groups, **NB01–05 only** | 5 | `CHECKPOINT.md` must pass (`‖log(exp(φ)) − φ‖ < 1e-13`) |
| 9 | 6 — Kalman Filter, **NB01–03 only** (Bayes filter, KF, EKF) | 3 | — |

**Core total**: 35 notebooks + 1 project. The Module 3 camera-calibration project is the one required core project — it's the payoff of Gauss-Newton and the template for everything after. Module 1–2 projects are optional extra practice; skip them if you're on schedule.

Fast-tracking Modules 1–2 compresses the core to ~6–7 weeks. If either checkpoint fails, stop and re-do that module — Modules 5's exp/log maps and Module 3's Gauss-Newton are the two load-bearing skills for every advanced track.

### Learning aids (every module)

- **`SELF_TEST.md`** — in every module: closed-book questions with hidden solutions. Take it **after the module's notebooks, before its project** (Modules 5 and 6 split theirs into a core part and a track part). Each states its passing bar; below it, redo the weak notebook before moving on. These are formative — the summative exam is `FINAL_ASSESSMENT.md` at the end.
- **`HINTS.md`** — in Modules 3–8 (the ones where people actually get stuck): progressive hints per notebook and project phase. Discipline: stuck ≥ 30 minutes → open **one** hint level → retry. Don't binge-read them; the struggle is the learning.
- **`CHECKPOINT.md`** — in Modules 3, 5, 7, 8: hard pass/fail code gates. Non-negotiable.

---

## Phase 2 — Advanced Tracks (Months 3–7, pick 2–3)

Every track assumes the core is done. Prerequisites between tracks are listed explicitly — otherwise order is your choice.

| Track | Content | Duration | Prerequisites beyond core |
|-------|---------|----------|---------------------------|
| **A — Visual SLAM** | Module 5 NB06–07 (PnP, bundle adjustment) + **ICP project** (`5/project`) + **visual odometry on KITTI** (`4/project`) | ~6 wks | none |
| **B — Multi-Sensor Fusion** | Module 6 NB04–06 (UKF, sensor fusion, particle filter) + **pedestrian EKF + GPS/IMU fusion project** | ~4 wks | none |
| **C — Inertial Navigation** | Module 7 NB01–06 (IMU noise, Allan variance, preintegration) + **preintegration on KITTI raw** | ~6 wks | Track B recommended |
| **D — LiDAR SLAM** | Module 8 NB01–06 (NDT/GICP, LOAM) + **LiDAR odometry on KITTI** | ~7 wks | Track C for NB06 (LiDAR-IMU fusion); NB01–05 need core only |
| **E — Deep Learning for Perception** | Module 10 NB01–08 (MLP → CNN → Transformer) + **SuperPoint-style feature matching** | ~7 wks | Track A recommended before the project (builds on the VO pipeline) |
| **F — Classical ML** | Module 11 NB01–04 + **fault detection in sensor data** | ~3 wks | none |
| **Capstone — MAP & Factor Graphs** | Module 9 NB01–04: everything reframed as weighted least squares; SE(3) pose-graph SLAM with loop closure and a robust back end; read a real SLAM paper (ORB-SLAM3, LIO-SAM, or VINS-Mono) | ~2 wks | do this **last**, whatever tracks you chose |

### Sample paths (4–5 month budget ≈ 17–22 weeks)

- **Visual SLAM researcher**: A (6) → B (4) → E (7) → Capstone (2) = 19 wks
- **Robotics / autonomous vehicles**: B (4) → C (6) → D (7) → Capstone (2) = 19 wks
- **Perception + ML**: A (6) → E (7) → F (3) → Capstone (2) = 18 wks

---

## Final Assessment

The course ends with a formal evaluation — see **`FINAL_ASSESSMENT.md`**:

- **Part A — Core exam** (everyone): closed-book theory questions + from-memory coding gates with runnable pass/fail checks, one per core module.
- **Part B — Track evaluations** (one per completed track): quantitative acceptance criteria on each track's project (e.g., VO drift %, fusion RMSE improvement, LOAM drift, HPatches score).
- **Part C — Capstone defense**: map a real SLAM paper's math onto the course modules, scored against a 10-point rubric.

The last week of the Capstone block is budgeted for this. A trainee who passes A + B (for their tracks) + C has demonstrably reached the course goal.

---

## The One Idea Behind Everything

$$x^* = \argmin_x \sum_i \| h_i(x) - z_i \|^2_{\Sigma_i}$$

Every algorithm in this course — Kalman filter, bundle adjustment, ICP, preintegration — is an instance of this: find the state that best explains the measurements, weighted by uncertainty. The capstone (Module 9) makes this explicit.

---

## Dependency Map

```
CORE:  1 → 2 → 3 → 4 → 5(NB01–05) → 6(NB01–03)
                              │
TRACKS (pick 2–3):            ├→ A  Visual SLAM (5/NB06–07 + projects)
                              ├→ B  Sensor Fusion (6/NB04–06 + project)
                              ├→ C  Inertial Nav (7)          [B recommended]
                              ├→ D  LiDAR SLAM (8)            [C for NB06]
                              ├→ E  Deep Learning (10)        [A recommended]
                              └→ F  Classical ML (11)
                                       │
CAPSTONE:                     9  MAP + Factor Graphs (always last)
```

---

## Projects by Module

| Module | Project | Phase |
|--------|---------|-------|
| 3 | Camera lens calibration from scratch | **Core** (required) |
| 4 | Monocular visual odometry on KITTI (needs Module 5 NB06–07 first) | Track A |
| 5 | Point cloud registration (ICP) on SE(3) | Track A |
| 6 | Pedestrian tracking with EKF + GPS/IMU fusion | Track B |
| 7 | IMU preintegration on KITTI raw data | Track C |
| 8 | LiDAR odometry on KITTI (LOAM-style) | Track D |
| 10 | Learned feature matching (SuperPoint-style) | Track E |
| 11 | Fault detection in sensor data | Track F |

**Total**: 67 notebooks. Core = 35 notebooks in ~2 months; tracks = your pick of the remaining 32 + projects in 4–5 months.
