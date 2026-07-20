"""Figures for all four phases. Agg backend, headless, written to output/.

Colour is assigned by role and held fixed across every figure: the true/ground-truth
value is always green, the linear (Zhang) estimate is always gold, the final
nonlinear estimate is always blue, and anything wrong/rejected/before-robustifying
is always red -- so a mapping learned on figure 1 still holds on figure 4.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 -- registers the '3d' projection
import numpy as np

from camera import BOARD_COLS, BOARD_ROWS, generate_checkerboard, rotation_matrix

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

BLUE = '#2b6cb0'    # final nonlinear estimate / correct method
RED = '#c53030'     # wrong / rejected / before-robustifying
GREEN = '#38a169'   # ground truth
GOLD = '#b7791f'    # linear (Zhang) estimate / secondary comparison
GRAY = '#718096'    # reference lines, de-emphasised context


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def _path(name):
    return os.path.join(_ensure_output_dir(), name)


def _save(fig, name):
    path = _path(name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------ Phase 1

def plot_board_poses(ground_truth):
    """3D view of every simulated board pose in the camera frame (README Phase 1:
    'plot all simulated views showing the board pose in 3D')."""
    board = generate_checkerboard()
    poses = ground_truth['poses']
    n = len(poses)
    corner_idx = [0, BOARD_COLS - 1, BOARD_ROWS * BOARD_COLS - 1, (BOARD_ROWS - 1) * BOARD_COLS]
    cmap = plt.get_cmap('viridis')

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection='3d')

    axis_len = 120.0
    ax.quiver(0, 0, 0, axis_len, 0, 0, color=GRAY, lw=1.3, arrow_length_ratio=0.08)
    ax.quiver(0, 0, 0, 0, axis_len, 0, color=GRAY, lw=1.3, arrow_length_ratio=0.08)
    ax.quiver(0, 0, 0, 0, 0, axis_len, color=GRAY, lw=1.3, arrow_length_ratio=0.08)
    ax.text(axis_len, 0, 0, 'X', color=GRAY)
    ax.text(0, axis_len, 0, 'Y', color=GRAY)
    ax.text(0, 0, axis_len, 'Z (optical axis)', color=GRAY)
    ax.scatter([0], [0], [0], color=RED, s=90, marker='^', label='camera', depthshade=False)

    for i, (rvec, tvec) in enumerate(poses):
        R = rotation_matrix(rvec)
        pc = (R @ board.T).T + tvec
        color = cmap(i / max(n - 1, 1))
        poly = pc[corner_idx]
        poly = np.vstack([poly, poly[0]])
        ax.plot(poly[:, 0], poly[:, 1], poly[:, 2], color=color, lw=1.8)
        ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], color=color, s=6, alpha=0.7)

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f'Phase 1: {n} simulated board poses (camera frame, camera at origin)')
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc='upper left')
    return _save(fig, 'phase1_poses.png')


# ------------------------------------------------------------------------ Phase 2

def plot_intrinsics_comparison(true_vals, linear_vals, nonlinear_vals):
    """Grouped bar chart: true vs Zhang (linear) vs final LM (nonlinear) intrinsics
    (README Phase 2 deliverable: 'table: linear vs true vs final')."""
    labels = ['fx', 'fy', 'cx', 'cy']
    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width, true_vals, width, label='true', color=GREEN)
    ax.bar(x, linear_vals, width, label='linear (Zhang)', color=GOLD)
    ax.bar(x + width, nonlinear_vals, width, label='nonlinear (LM)', color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('pixels')
    ax.set_title('Phase 2 -> 3: intrinsics estimate vs ground truth')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    return _save(fig, 'phase2_intrinsics.png')


# ------------------------------------------------------------------------ Phase 3

def plot_reprojection_histograms(errors_linear, errors_nonlinear_clean):
    """Before (Phase 2 linear estimate) vs after (Phase 3 nonlinear refinement)
    reprojection-error histograms (README Phase 3 deliverable), both on the same
    clean (no-outlier) dataset so the comparison isolates what nonlinear refinement
    itself buys. (The contaminated-data blowup this doesn't fix is Figure 4's
    story, at a scale ~100x larger -- plotting it here would just flatten this one.)
    """
    errors_linear = np.asarray(errors_linear)
    errors_nonlinear_clean = np.asarray(errors_nonlinear_clean)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)

    axes[0].hist(errors_linear, bins=40, color=GOLD, alpha=0.9)
    axes[0].axvline(np.sqrt(np.mean(errors_linear ** 2)), color=GRAY, ls='--', label='RMS')
    axes[0].set_title('Phase 2: linear-estimate reprojection error')
    axes[0].set_xlabel('pixels')
    axes[0].set_ylabel('count')
    axes[0].legend()

    axes[1].hist(errors_nonlinear_clean, bins=40, color=BLUE, alpha=0.9)
    axes[1].axvline(np.sqrt(np.mean(errors_nonlinear_clean ** 2)), color=GRAY, ls='--', label='RMS')
    axes[1].set_title('Phase 3: nonlinear-refinement reprojection error (same data)')
    axes[1].set_xlabel('pixels')
    axes[1].legend()

    return _save(fig, 'phase3_reprojection_hist.png')


# ------------------------------------------------------------------------ Phase 4

def plot_phase4_outliers(rows_before, rows_after, errors_before_flat, true_outlier_mask):
    """Left: per-image mean reprojection error, before vs after robustification
    (README Phase 4 deliverable: 'per-image reprojection error bar chart', and
    'can you identify which images have the most outliers?'). Right: the Huber-fit
    error distribution split by ground truth -- shows the separation that makes
    thresholding it (rather than the raw least-squares fit) work.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    n = len(rows_before)
    xi = np.arange(n)
    width = 0.35
    ax = axes[0]
    ax.bar(xi - width / 2, [r['mean'] for r in rows_before], width, color=RED,
          label='before robustification')
    ax.bar(xi + width / 2, [r['mean'] for r in rows_after], width, color=BLUE,
          label='after (huber-then-hard)')
    n_out_by_image = [int(np.sum(r.get('n_flagged', 0))) for r in rows_before]
    for i, n_out in enumerate(n_out_by_image):
        if n_out:
            ax.annotate(str(n_out), (i, max(rows_before[i]['mean'], rows_after[i]['mean'])),
                       textcoords='offset points', xytext=(0, 3), ha='center', fontsize=8,
                       color=RED)
    ax.set_xlabel('image index')
    ax.set_ylabel('mean reprojection error (px)')
    ax.set_title('Phase 4: per-image error before/after (labels = true outlier count)')
    ax.set_xticks(xi)
    ax.legend()

    errors_before_flat = np.asarray(errors_before_flat)
    true_outlier_mask = np.asarray(true_outlier_mask, dtype=bool)
    ax2 = axes[1]
    ax2.hist(errors_before_flat[~true_outlier_mask], bins=40, color=GRAY, alpha=0.7,
            label='true inliers')
    ax2.hist(errors_before_flat[true_outlier_mask], bins=20, color=RED, alpha=0.85,
            label='true outliers')
    ax2.set_yscale('log')
    ax2.set_xlabel('reprojection error (px), Huber-IRLS fit')
    ax2.set_ylabel('count (log scale)')
    ax2.set_title('Error distribution used for outlier classification')
    ax2.legend()

    return _save(fig, 'phase4_outliers.png')
