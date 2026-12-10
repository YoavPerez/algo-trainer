"""Figures for all five phases. Agg backend, headless, written to output/.

Colour is assigned by role and held fixed across every figure (the module 2/3
solutions' convention): the estimate/primary method is blue, the wrong/naive/failing
thing is red, ground truth is green, a secondary comparison is gold, reference lines
are gray.
"""

import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

BLUE = '#2b6cb0'
RED = '#c53030'
GREEN = '#38a169'
GOLD = '#b7791f'
GRAY = '#718096'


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

def plot_feature_matches(img1, img2, p1, p2, inlier_mask, title='Feature matches'):
    """Side-by-side match visualization, inliers green / outliers red (README
    Phase 1 deliverable)."""
    h, w = img1.shape
    canvas = np.zeros((h, 2 * w), np.uint8)
    canvas[:, :w] = img1
    canvas[:, w:] = img2
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(canvas_rgb)
    for i in range(len(p1)):
        x1, y1 = p1[i]
        x2, y2 = p2[i]
        color = GREEN if inlier_mask[i] else RED
        ax.plot([x1, x2 + w], [y1, y2], color=color, lw=0.5, alpha=0.6)
    n_in, n_out = int(inlier_mask.sum()), int((~inlier_mask).sum())
    ax.set_title(f'{title} -- {n_in} inliers (green), {n_out} outliers (red)')
    ax.axis('off')
    return _save(fig, 'phase1_matches.png')


def plot_track_length_histogram(lengths_orb_free, lengths_klt=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(lengths_orb_free, bins=40, color=BLUE, alpha=0.85, label='KLT tracks')
    ax.axvline(np.median(lengths_orb_free), color=GRAY, ls='--', label='median')
    ax.set_xlabel('track length (frames survived)')
    ax.set_ylabel('count')
    ax.set_title('Phase 1: feature track length distribution')
    ax.legend()
    return _save(fig, 'phase1_track_lengths.png')


def plot_strategy_comparison(rows):
    frames = [r['frame'] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(frames))
    width = 0.35
    ax.bar(x - width / 2, [r['orb_inliers'] for r in rows], width, color=GOLD, label='ORB + ratio test')
    ax.bar(x + width / 2, [r['klt_inliers'] for r in rows], width, color=BLUE, label='KLT optical flow')
    ax.set_xticks(x)
    ax.set_xticklabels([str(f) for f in frames])
    ax.set_xlabel('frame index')
    ax.set_ylabel('E-RANSAC inliers')
    ax.set_title('Phase 1: ORB+ratio vs KLT (inlier count after RANSAC)')
    ax.legend()
    return _save(fig, 'phase1_strategy_comparison.png')


# ------------------------------------------------------------------------ Phase 2

def plot_pose_errors(rows):
    frames = [r['frame'] for r in rows if r['rot_err_deg'] is not None]
    rot = [r['rot_err_deg'] for r in rows if r['rot_err_deg'] is not None]
    t_err = [r['t_err_deg'] for r in rows if r['rot_err_deg'] is not None]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(frames, rot, color=BLUE, lw=1.2)
    axes[0].axhline(1.0, color=GRAY, ls='--', label='1 deg bar')
    axes[0].set_ylabel('rotation error (deg)')
    axes[0].set_title('Phase 2: relative-pose error per frame')
    axes[0].legend()

    axes[1].plot(frames, t_err, color=GOLD, lw=1.2)
    axes[1].set_ylabel('translation direction error (deg)')
    axes[1].set_xlabel('frame index')

    return _save(fig, 'phase2_pose_errors.png')


# ------------------------------------------------------------------------ Phase 3

def plot_trajectory_comparison(gt_pos, naive_aligned, primary_aligned):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(gt_pos[:, 0], gt_pos[:, 2], color=GREEN, lw=2, label='ground truth')
    ax.plot(naive_aligned[:, 0], naive_aligned[:, 2], color=RED, lw=1.3, ls='--',
           label='naive (pairwise + depth-ratio scale)')
    ax.plot(primary_aligned[:, 0], primary_aligned[:, 2], color=BLUE, lw=1.3,
           label='primary (PnP-against-map)')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title('Phase 3: top-down trajectory (Sim(3)-aligned)')
    ax.axis('equal')
    ax.legend()
    ax.grid(alpha=0.25)
    return _save(fig, 'phase3_trajectory.png')


def plot_scale_stability(naive_scales, primary_step_mag, naive_step_mag):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(naive_scales, color=RED, lw=1.2)
    axes[0].axhline(1.0, color=GRAY, ls='--')
    axes[0].set_title("Naive method's explicit per-step scale factor")
    axes[0].set_xlabel('step')
    axes[0].set_ylabel('scale')

    axes[1].plot(naive_step_mag, color=RED, lw=1.0, alpha=0.8, label='naive')
    axes[1].plot(primary_step_mag, color=BLUE, lw=1.0, alpha=0.8, label='primary (PnP-map)')
    axes[1].set_title('Per-step translation magnitude (m)')
    axes[1].set_xlabel('step')
    axes[1].legend()

    return _save(fig, 'phase3_scale_stability.png')


# ------------------------------------------------------------------------ Phase 4

def plot_ba_comparison(gt_pos, pairwise_aligned, ba_aligned, rmse_rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 2], color=GREEN, lw=2, label='ground truth')
    ax.plot(pairwise_aligned[:, 0], pairwise_aligned[:, 2], color=GOLD, lw=1.2,
           label='PnP-map, no BA')
    ax.plot(ba_aligned[:, 0], ba_aligned[:, 2], color=BLUE, lw=1.2, label='PnP-map + windowed BA')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title('Phase 4: trajectory with/without windowed BA')
    ax.axis('equal')
    ax.legend()
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    Ws = [r['W'] for r in rmse_rows]
    before = [r['rmse_before'] if r['rmse_before'] is not None else 0 for r in rmse_rows]
    after = [r['rmse_after'] if r['rmse_after'] is not None else 0 for r in rmse_rows]
    x = np.arange(len(Ws))
    width = 0.35
    ax2.bar(x - width / 2, before, width, color=GOLD, label='pairwise-only')
    ax2.bar(x + width / 2, after, width, color=BLUE, label='windowed BA')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'W={w}' for w in Ws])
    ax2.set_ylabel('reprojection RMSE (px)')
    ax2.set_title('Phase 4: RMSE by window size')
    ax2.legend()

    return _save(fig, 'phase4_ba_comparison.png')


# ------------------------------------------------------------------------ Phase 5

def plot_drift_vs_distance(drift):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(drift['distance'], drift['error_pct'], color=BLUE, lw=1.3)
    ax.axhline(1.0, color=GOLD, ls='--', label='1%')
    ax.axhline(5.0, color=RED, ls='--', label='5%')
    ax.set_xlabel('distance traveled (m)')
    ax.set_ylabel('cumulative position error (% of distance)')
    ax.set_title('Phase 5: drift vs distance traveled')
    ax.legend()
    return _save(fig, 'phase5_drift.png')


def plot_feature_starvation(feature_counts, pose_errors=None):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(feature_counts, color=BLUE, lw=1.2)
    ax1.axhline(50, color=RED, ls='--', label='50-feature floor')
    ax1.set_xlabel('frame index')
    ax1.set_ylabel('tracked features', color=BLUE)
    ax1.legend(loc='upper left')

    if pose_errors is not None:
        ax2 = ax1.twinx()
        ax2.plot(pose_errors, color=GOLD, lw=1.0, alpha=0.7)
        ax2.set_ylabel('position error (m)', color=GOLD)

    ax1.set_title('Phase 5: feature count vs pose error')
    return _save(fig, 'phase5_feature_starvation.png')


def plot_failure_frames(sequence, worst_frames):
    n = len(worst_frames)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, row in zip(axes, worst_frames):
        img = sequence.get_image(row['frame'])
        ax.imshow(img, cmap='gray')
        ax.set_title(f"frame {row['frame']}\n{row['injected_failure']}\nstep={row['step_size_m']:.2f}m",
                    fontsize=9)
        ax.axis('off')
    fig.suptitle('Phase 5: worst-drift frames, annotated')
    return _save(fig, 'phase5_failure_frames.png')
