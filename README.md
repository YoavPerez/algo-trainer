# Course Overview

**Goal**: Go from math foundations to reading and implementing modern SLAM papers — in **6–7 months**.

The course has two phases:

1. **Core Foundations** (required, ~2 months) — the math every track depends on. Done in order; each module's `SKIP_TEST.md` lets you skip what you already know (never the gates or the required project).
2. **Advanced Tracks** (4–5 months) — a menu of self-contained specializations. Pick 2–3 based on where you're headed; every track assumes only the core.

**Pace assumption**: ~10–14 hours/week. If you have less, stretch the calendar — don't skip notebooks.

---

## Start Here (day 1, ~1 hour)

**1. Set up one Python environment** (Python 3.10–3.12). Use a virtual environment so Jupyter runs the same Python you installed packages into — the most common day-1 failure is a notebook saying `No module named torch` because the kernel is a different Python.

```bash
git clone <this repo> && cd algo-trainer
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name algo-trainer      # then pick the "algo-trainer" kernel in Jupyter
python -c "import numpy, scipy, torch, cv2, open3d; print('ok')"
python -m jupyter notebook
```

No GPU is needed: every notebook runs on a laptop CPU (the slowest take a few minutes). Large datasets (KITTI) are only needed for track projects — each project README says what to download and where to put it. Don't commit datasets.

**2. Know how every module is laid out** — the same files everywhere:

| File / folder | When | What it is |
|---|---|---|
| `README.md` | first | *How to Work This Module* — the exact order of steps below, for that module |
| `SKIP_TEST.md` | before the notebooks | big-picture questions + a from-memory coding check; tells you what you may skip |
| `intro/` | before each notebook | the video(s) to watch before opening it, plus vocabulary |
| `zero-to-hero/NN_*.ipynb` | in order | the lessons. Each has **Your Turn** functions with a test cell that must print *passed*, a **🤔 Stop and Think** cell (predict before you run), and exercises ending in an **🔬 Open investigation** |
| `HINTS.md` *(3–8)* | when stuck ≥ 30 min | progressive hints — open one level, retry |
| `CHECKPOINT.md` *(3, 5, 7, 8)* | after the notebooks | hard pass/fail gate, written from memory |
| `SELF_TEST.md` | after the notebooks | closed-book big-picture questions, solutions folded |
| `project/` | last | fixed inputs, required outputs, numeric acceptance criteria |

**3. Start**: open `1 - linear-algebra/README.md` and follow its *How to Work This Module* list.

**Working rules** (these decide whether the course works for you):
- Type the code yourself. Don't paste solutions from an LLM or the internet into a **Your Turn** cell — the test cell checks your code, but only you can check your understanding. Ask an LLM to *explain*, not to *write*.
- Write your Stop-and-Think predictions down before running. Being wrong there is the point.
- Keep a short log per notebook: what surprised you, what you'd explain to a colleague. It becomes your notes for the final assessment.

---

## Phase 1 — Core Foundations (Weeks 1–9)

| Weeks | Module | Notebooks | Gate / milestone |
|-------|--------|-----------|------------------|
| 1–2 | 1 — Linear Algebra | 8 | — (the skip test may let you skip notebooks) |
| 3–4 | 2 — Statistics for AI | 8 | — |
| 5–6 | 3 — Least Squares | 7 | `CHECKPOINT.md` (your own GN + LM) must pass |
| 7–8 | 4 — 3D Geometry + **camera calibration project** | 4 | project acceptance criteria |
| 8–9 | 5 — Lie Groups, **NB01–05 only** | 5 | `CHECKPOINT.md` must pass (`‖log(exp(φ)) − φ‖ < 1e-13`) |
| 9 | 6 — Kalman Filter, **NB01–03 only** (Bayes filter, KF, EKF) | 3 | — |

**Core total**: 35 notebooks + 1 project. The camera-calibration project (`4 - 3d-geometry/project/`) is the one required core project — it's the payoff of Module 3's Gauss-Newton applied to Module 4's camera model, and the template for everything after. Module 1–2 projects are optional extra practice; skip them if you're behind schedule.

Skipping parts of Modules 1–2 via their skip tests compresses the core to ~6–7 weeks. If either checkpoint (Module 3 or Module 5) fails, stop and re-do that module — Module 5's exp/log maps and Module 3's Gauss-Newton are the two load-bearing skills for every advanced track.

### Learning aids (every module)

- **`SKIP_TEST.md`** — in every module: take it **before** the notebooks. Big-picture questions (each mapped to the notebook that teaches it) plus a from-memory coding check with runnable asserts. Its decision table tells you what you may skip; gates (`CHECKPOINT.md`) and required projects are never skipped.
- **Stop and Think / Open investigation** — every notebook has predict-before-you-run questions before its checkpoints, and one open-ended experiment (no recipe) in its exercises. Don't skip these: they are where understanding is tested, the checkpoints only test implementation.

- **`SELF_TEST.md`** — in every module: closed-book questions with hidden solutions. Take it **after the module's notebooks, before its project** (Modules 5 and 6 split theirs into a core part and a track part). Each states its passing bar; below it, redo the weak notebook before moving on. These are formative — the summative exam is `FINAL_ASSESSMENT.md` at the end.
- **`HINTS.md`** — in Modules 3–8 (the ones where people actually get stuck): progressive hints per notebook and project phase. Discipline: stuck ≥ 30 minutes → open **one** hint level → retry. Don't binge-read them; the struggle is the learning.
- **`CHECKPOINT.md`** — in Modules 3, 5, 7, 8: hard pass/fail code gates. Non-negotiable.

---

## Phase 2 — Advanced Tracks (Months 3–7, pick 2–3)

Every track assumes the core is done. Prerequisites between tracks are listed explicitly — otherwise order is your choice.

| Track | Content | Duration | Prerequisites beyond core |
|-------|---------|----------|---------------------------|
| **A — Visual SLAM** | Module 5 NB06–07 (PnP, bundle adjustment) + **ICP project** (`5/project`) + **visual odometry on KITTI** (`5/project-vo`) | ~6 wks | none |
| **B — Multi-Sensor Fusion** | Module 6 NB04–06 (UKF, sensor fusion, particle filter) + **pedestrian EKF + GPS/IMU fusion project** | ~4 wks | none |
| **C — Inertial Navigation** | Module 7 NB01–06 (IMU noise, Allan variance, preintegration) + **preintegration on KITTI raw** | ~6 wks | Track B recommended |
| **D — LiDAR SLAM** | Module 8 NB01–06 (NDT/GICP, LOAM) + **LiDAR odometry on KITTI** | ~7 wks | Track C for NB06 and project Phase 5 (LiDAR-IMU); the rest needs core only |
| **E — Deep Learning for Perception** | Module 10 NB01–08 (MLP → CNN → Transformer) + **SuperPoint-style feature matching** | ~7 wks | Track A recommended (project Phase 3 plugs into its VO; a core-only two-view substitute is provided) |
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
CORE:  1 → 2 → 3 → 4 (+ calibration project) → 5(NB01–05) → 6(NB01–03)
                                                     │
TRACKS (pick 2–3):                                   ├→ A  Visual SLAM (5/NB06–07, 5/project, 5/project-vo)
                                                     ├→ B  Sensor Fusion (6/NB04–06 + project)
                                                     ├→ C  Inertial Nav (7)          [B recommended]
                                                     ├→ D  LiDAR SLAM (8)            [C for NB06 / Phase 5]
                                                     ├→ E  Deep Learning (10)        [A recommended]
                                                     └→ F  Classical ML (11)
                                                              │
CAPSTONE:                                            9  MAP + Factor Graphs (always last)
```

---

## Projects by Module

| Module | Project | Phase |
|--------|---------|-------|
| 4 | Camera lens calibration from scratch (`4/project`) | **Core** (required) |
| 5 | Point cloud registration (ICP) on SE(3) (`5/project`) | Track A |
| 5 | Monocular visual odometry on KITTI (`5/project-vo`, after NB06–07) | Track A |
| 6 | Pedestrian tracking with EKF + GPS/IMU fusion | Track B |
| 7 | IMU preintegration on KITTI raw data | Track C |
| 8 | LiDAR odometry on KITTI (LOAM-style) | Track D |
| 10 | Learned feature matching (SuperPoint-style) | Track E |
| 11 | Fault detection in sensor data | Track F |

**Total**: 68 notebooks. Core = 35 notebooks + 1 project in ~2 months; tracks = your pick of the rest + projects in 4–5 months.
