"""Phase 4 -- robustification and outlier detection.

The naive reading of the README's Phase-4 recipe ("compute per-point reprojection
errors after Phase 3, flag error > 2 px, refit excluding them") turns out to only
work if you classify against the *right* fit. Phase 3's plain least-squares fit on
the contaminated dataset is itself dragged badly off by the ~5% mismatched corners
(squared loss weights a 100 px outlier 10,000x an 1 px inlier) -- so thresholding its
own residuals at 2 px flags most of the *inliers* too (their errors inherit the
fit's systematic bias), which would blow the README's <=10% false-alarm bar.

The fix is exactly what NB05/HINTS.md already teach: get a Huber-IRLS fit first
(`solvers.irls`), which down-weights the outliers' influence on the *parameters*
without needing to know which points they are, and threshold *that* fit's residuals
instead. This module reports all three points on that spectrum, so the README's key
question -- "hard rejection vs Huber loss, which works better?" -- has real numbers
behind it:

    (A) naive     -- threshold the plain-LS fit's own residuals (shown to fail)
    (B) huber_only -- Huber-IRLS fit, no hard classification at all
    (C) huber_then_hard -- classify against the Huber fit, then do a final clean
                           least-squares refit excluding the flagged points
"""

import numpy as np

from phase3_refine import full_residuals, full_jacobian, per_point_errors, reprojection_rms, refine
from solvers import irls


def classify_outliers(errors, threshold=2.0):
    """errors: (n,) per-point reprojection error (or a list of such arrays, one per
    image). Returns a boolean mask, True = outlier, same shape(s) as `errors`.
    """
    if isinstance(errors, list):
        return [np.abs(e) > threshold for e in errors]
    return np.abs(errors) > threshold


def classify_outliers_adaptive(errors, k=2.0):
    """Alternative to a fixed pixel threshold (README: 'or 2sigma from the
    distribution'): flag points whose error exceeds k robust-sigmas, sigma
    estimated via MAD (solvers.robust_scale) so the estimate itself isn't corrupted
    by the outliers it's trying to find."""
    from solvers import robust_scale
    flat = np.concatenate(errors) if isinstance(errors, list) else errors
    sigma = robust_scale(flat)
    if sigma < 1e-9:
        sigma = np.std(flat) if np.std(flat) > 1e-9 else 1.0
    threshold = k * sigma
    return classify_outliers(errors, threshold), threshold


def score_outlier_detection(pred_outlier_mask, true_outlier_mask):
    """Recall / false-alarm rate / precision of outlier flags against the ground
    truth injected by phase1_simulate."""
    pred = np.asarray(pred_outlier_mask, dtype=bool)
    true = np.asarray(true_outlier_mask, dtype=bool)
    tp = int(np.sum(pred & true))
    fn = int(np.sum(~pred & true))
    fp = int(np.sum(pred & ~true))
    tn = int(np.sum(~pred & ~true))
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    return {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
            'recall': recall, 'false_alarm_rate': false_alarm_rate, 'precision': precision}


def per_image_error_summary(errors_per_image, outlier_masks_per_image=None):
    """One row per image: mean/median/max reprojection error and outlier count --
    the README's 'can you identify which images have the most outliers?'."""
    rows = []
    for i, e in enumerate(errors_per_image):
        row = {'image': i, 'mean': float(np.mean(e)), 'median': float(np.median(e)),
               'max': float(np.max(e))}
        if outlier_masks_per_image is not None:
            row['n_flagged'] = int(np.sum(outlier_masks_per_image[i]))
        rows.append(row)
    return rows


def robustify(theta_lsq, observations, threshold=2.0, huber_max_iter=30, huber_delta=None,
             refit_max_iter=200):
    """Run all three strategies described above and package the comparison.

    Args:
        theta_lsq: the Phase 3 plain-least-squares fit (on the *full*, contaminated
            dataset -- this is strategy (A)'s starting point and also the refit
            starting point for (C))
        observations: the Phase 1 dataset (with `outlier_mask` ground truth)
        threshold: hard-rejection pixel threshold (README default: 2.0)

    Returns a dict with keys 'naive', 'huber_only', 'huber_then_hard', each holding
    {'theta', 'rmse_inliers', 'masks' (per-image inlier bool arrays), 'score'
    (vs ground truth, where applicable)}, plus 'true_outlier_mask' (flat) and
    'errors_lsq' / 'errors_huber' (flat, for the before/after histograms).
    """
    def rfn(th):
        return full_residuals(th, observations)

    def jfn(th):
        return full_jacobian(th, observations)

    true_mask = np.concatenate([o['outlier_mask'] for o in observations])

    # ----- (A) naive: threshold the plain-LS fit's own (corrupted) residuals
    errors_lsq = per_point_errors(theta_lsq, observations)
    naive_outlier_masks = classify_outliers(errors_lsq, threshold)
    naive_inlier_masks = [~m for m in naive_outlier_masks]
    naive_flat_outlier = np.concatenate(naive_outlier_masks)
    naive_score = score_outlier_detection(naive_flat_outlier, true_mask)
    theta_naive_refit, _ = refine(theta_lsq, observations, masks=naive_inlier_masks,
                                  method='lm', max_iter=refit_max_iter, verbose=False)

    # ----- (B) Huber-IRLS only, no hard classification
    theta_huber, _ = irls(rfn, jfn, theta_lsq, delta=huber_delta, max_iter=huber_max_iter)
    errors_huber = per_point_errors(theta_huber, observations)

    # ----- (C) classify against the Huber fit, then a final clean LS refit
    hard_outlier_masks = classify_outliers(errors_huber, threshold)
    hard_inlier_masks = [~m for m in hard_outlier_masks]
    hard_flat_outlier = np.concatenate(hard_outlier_masks)
    hard_score = score_outlier_detection(hard_flat_outlier, true_mask)
    theta_hard, _ = refine(theta_lsq, observations, masks=hard_inlier_masks,
                           method='lm', max_iter=refit_max_iter, verbose=False)

    return {
        'true_outlier_mask': true_mask,
        'errors_lsq': np.concatenate(errors_lsq),
        'errors_huber': np.concatenate(errors_huber),
        'naive': {
            'theta': theta_naive_refit,
            'masks': naive_inlier_masks,
            'score': naive_score,
            'rmse_inliers': reprojection_rms(theta_naive_refit, observations, masks=naive_inlier_masks),
        },
        'huber_only': {
            'theta': theta_huber,
            'rmse_all': reprojection_rms(theta_huber, observations),
        },
        'huber_then_hard': {
            'theta': theta_hard,
            'masks': hard_inlier_masks,
            'score': hard_score,
            'rmse_inliers': reprojection_rms(theta_hard, observations, masks=hard_inlier_masks),
            # Errors at the *retained* points only. The excluded ones are still
            # genuinely ~40-100px off (that's why they were excluded) -- including
            # them here would make "after robustification" summaries (e.g. the
            # per-image bar chart) look artificially bad for images that happened
            # to have more flagged corners, even though those corners no longer
            # influence the fit or its quality.
            'errors_final': per_point_errors(theta_hard, observations, masks=hard_inlier_masks),
        },
    }
