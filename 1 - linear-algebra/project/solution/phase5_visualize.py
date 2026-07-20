"""Phase 5 - Figures and the animated demo.

Everything renders through the Agg backend and writes to `output/`, so the whole
pipeline runs headless (CI, WSL, a box with no display). The animation is written
as a GIF via Pillow so no ffmpeg install is required.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

import phase2_denoise as p2
import phase3_ik as p3

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def _draw_skeleton(ax, P, model, color, lw=2.0, alpha=1.0, label=None, marker='o', ms=4):
    """Draw one stick figure. Returns the artists so the animation can update them."""
    lines = []
    for i, (parent, child, _) in enumerate(model.bones):
        a = P[model.joint_index[parent]]
        b = P[model.joint_index[child]]
        (ln,) = ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=color, lw=lw,
                        alpha=alpha, label=label if i == 0 else None,
                        solid_capstyle='round')
        lines.append(ln)
    (pts,) = ax.plot(P[:, 0], P[:, 1], marker, color=color, ms=ms, alpha=alpha, ls='none')
    return lines, pts


def _update_skeleton(lines, pts, P, model):
    for b, (parent, child, _) in enumerate(model.bones):
        a = P[model.joint_index[parent]]
        c = P[model.joint_index[child]]
        lines[b].set_data([a[0], c[0]], [a[1], c[1]])
    pts.set_data(P[:, 0], P[:, 1])


def _limits(*matrices, pad=0.15):
    P = np.vstack([np.asarray(m).reshape(-1, 2) for m in matrices])
    return (P[:, 0].min() - pad, P[:, 0].max() + pad,
            P[:, 1].min() - pad, P[:, 1].max() + pad)


def plot_singular_spectrum(noisy, clean=None, chosen_k=None, path=None):
    """Phase 2 diagnostic: the singular value spectrum and the rank sweep."""
    _ensure_output_dir()
    path = path or os.path.join(OUTPUT_DIR, 'phase2_svd_spectrum.png')
    s = p2.singular_values(noisy)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.semilogy(np.arange(1, len(s) + 1), s, 'o-', color='#2b6cb0', ms=4, label='noisy')
    if clean is not None:
        sc = p2.singular_values(clean)
        ax.semilogy(np.arange(1, len(sc) + 1), np.maximum(sc, 1e-18), 's--',
                    color='#38a169', ms=3, alpha=0.8, label='ground truth')
    if chosen_k:
        ax.axvline(chosen_k + 0.5, color='#c53030', ls=':', label=f'kept k={chosen_k}')
    ax.set_xlabel('index'); ax.set_ylabel('singular value (log)')
    ax.set_title('Singular value spectrum'); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ratio = p2.energy_ratio(noisy)
    ax.plot(np.arange(1, len(ratio) + 1), ratio, 'o-', color='#2b6cb0', ms=4)
    ax.axhline(0.95, color='grey', ls='--', lw=1, label='95% energy')
    if chosen_k:
        ax.axvline(chosen_k, color='#c53030', ls=':', label=f'k={chosen_k}')
    ax.set_xlabel('rank k'); ax.set_ylabel('cumulative energy')
    ax.set_title('Energy captured'); ax.set_ylim(0, 1.02); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[2]
    if clean is not None:
        ks, err = p2.rank_sweep(noisy, clean)
        ax.plot(ks, err, 'o-', color='#805ad5', ms=4)
        ax.axhline(p2.rmse(noisy, clean), color='#c53030', ls='--', lw=1, label='raw (no denoise)')
        if chosen_k:
            ax.axvline(chosen_k, color='#c53030', ls=':', label=f'k={chosen_k}')
        ax.set_xlabel('rank k'); ax.set_ylabel('RMSE vs ground truth')
        ax.set_title('Reconstruction error'); ax.legend(); ax.grid(alpha=0.3)
    else:
        ax.axis('off')

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_ik_convergence(histories, labels, path=None):
    """Phase 3 diagnostic: residual per iteration for one or more solves."""
    _ensure_output_dir()
    path = path or os.path.join(OUTPUT_DIR, 'phase3_ik_convergence.png')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for h, label in zip(histories, labels):
        h = np.maximum(np.asarray(h, dtype=float), 1e-18)
        ax.semilogy(np.arange(len(h)), h, 'o-', ms=3, label=label)
    ax.set_xlabel('iteration'); ax.set_ylabel('reprojection residual (RMS per joint)')
    ax.set_title('Jacobian IK convergence'); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_pose_space(pca, codes, path=None):
    """Phase 4 diagnostic: scree plot plus the 2D pose-space scatter."""
    _ensure_output_dir()
    path = path or os.path.join(OUTPUT_DIR, 'phase4_pose_space.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    n = min(10, len(pca.explained_variance_ratio_))
    idx = np.arange(1, n + 1)
    ax.bar(idx, pca.explained_variance_ratio_[:n], color='#2b6cb0', alpha=0.75, label='per component')
    ax.plot(idx, pca.cumulative_variance()[:n], 'o-', color='#c53030', ms=4, label='cumulative')
    ax.axhline(0.90, color='grey', ls='--', lw=1, label='90%')
    ax.set_xlabel('principal component'); ax.set_ylabel('explained variance')
    ax.set_title('Pose-space scree plot'); ax.set_ylim(0, 1.05); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    sc = ax.scatter(codes[:, 0], codes[:, 1] if codes.shape[1] > 1 else np.zeros(len(codes)),
                    c=np.arange(len(codes)), cmap='viridis', s=18)
    fig.colorbar(sc, ax=ax, label='frame')
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
    ax.set_title('Poses in the top-2 PC plane'); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def animate_pipeline(raw, denoised, thetas, roots, model, codes, path=None,
                     fps=20, max_frames=100, highlight_joints=None):
    """The Phase 5 demo: all four pipeline stages side by side, animated.

    Panel 1  raw noisy keypoints
    Panel 2  SVD-denoised keypoints
    Panel 3  the skeleton reconstructed from the fitted joint angles, with a few
             angles labelled in degrees
    Panel 4  every pose in PC1/PC2 space, current frame highlighted
    """
    _ensure_output_dir()
    path = path or os.path.join(OUTPUT_DIR, 'phase5_demo.gif')
    n_frames = min(len(raw), max_frames)
    highlight_joints = highlight_joints or ['l_elbow', 'l_knee', 'r_elbow', 'r_knee']

    fk = np.array([p3.forward_kinematics(np.concatenate([roots[i], thetas[i]]), model)
                   for i in range(n_frames)])

    fig, axes = plt.subplots(1, 4, figsize=(19, 5.2))
    xmin, xmax, ymin, ymax = _limits(raw[:n_frames], denoised[:n_frames], fk)

    for ax, title in zip(axes[:3], ('1. Raw 2D keypoints',
                                    '2. SVD-denoised',
                                    '3. Fitted skeleton (IK angles)')):
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal'); ax.grid(alpha=0.25); ax.set_title(title)

    raw0 = model.frame(raw, 0)
    den0 = model.frame(denoised, 0)
    raw_art = _draw_skeleton(axes[0], raw0, model, '#c53030', lw=1.5, alpha=0.75)
    den_art = _draw_skeleton(axes[1], den0, model, '#2b6cb0', lw=2.0)
    ghost_art = _draw_skeleton(axes[2], den0, model, '#2b6cb0', lw=5.0, alpha=0.3,
                               label='denoised observation', ms=7)
    fit_art = _draw_skeleton(axes[2], fk[0], model, '#38a169', lw=1.8, label='FK(theta)', ms=3)
    axes[2].legend(loc='upper left', fontsize=8)

    # Left-body labels sit to the left of their joint and right-body ones to the
    # right, so mirrored joints at the same height cannot overlap.
    label_side = [-1 if j.startswith('l_') else 1 for j in highlight_joints]
    labels = [axes[2].text(0, 0, '', fontsize=7, color='#276749',
                           ha='right' if side < 0 else 'left', va='center',
                           bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))
              for side in label_side]

    ax = axes[3]
    ax.scatter(codes[:n_frames, 0], codes[:n_frames, 1], c='#cbd5e0', s=14)
    (current,) = ax.plot([], [], 'o', color='#c53030', ms=11)
    (trail,) = ax.plot([], [], '-', color='#c53030', lw=1.2, alpha=0.6)
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2'); ax.grid(alpha=0.25)
    ax.set_title('4. Pose space (PCA)')

    suptitle = fig.suptitle('')

    def update(i):
        _update_skeleton(*raw_art, model.frame(raw, i), model)
        _update_skeleton(*den_art, model.frame(denoised, i), model)
        _update_skeleton(*ghost_art, model.frame(denoised, i), model)
        _update_skeleton(*fit_art, fk[i], model)
        for txt, joint, side in zip(labels, highlight_joints, label_side):
            b = model.bone_of_joint[joint]
            pos = fk[i][model.joint_index[joint]]
            txt.set_position((pos[0] + side * 0.03, pos[1]))
            txt.set_text(f'{joint}: {np.degrees(thetas[i][b]):+.0f}°')
        current.set_data([codes[i, 0]], [codes[i, 1]])
        lo = max(0, i - 25)
        trail.set_data(codes[lo:i + 1, 0], codes[lo:i + 1, 1])
        suptitle.set_text(f'Motion capture pose estimator - frame {i + 1}/{n_frames}')
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 // fps, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def plot_summary_frame(raw, denoised, thetas, roots, model, frame=0, path=None):
    """A single static frame of the same comparison, for the README / quick checks."""
    _ensure_output_dir()
    path = path or os.path.join(OUTPUT_DIR, 'phase5_frame.png')
    P_fit = p3.forward_kinematics(np.concatenate([roots[frame], thetas[frame]]), model)

    fig, ax = plt.subplots(figsize=(6, 7))
    _draw_skeleton(ax, model.frame(raw, frame), model, '#c53030', lw=1.2, alpha=0.5,
                   label='raw (noisy)', ms=3)
    # Denoised drawn as a thick halo so the thinner fitted skeleton sitting on top
    # of it reads as agreement rather than as a missing series.
    _draw_skeleton(ax, model.frame(denoised, frame), model, '#2b6cb0', lw=5.0,
                   alpha=0.35, label='SVD-denoised', ms=7)
    _draw_skeleton(ax, P_fit, model, '#38a169', lw=1.8, label='FK(fitted angles)', ms=3)
    ax.set_aspect('equal'); ax.grid(alpha=0.25); ax.legend(loc='upper left', fontsize=9)
    ax.set_title(f'Pipeline output, frame {frame}')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
