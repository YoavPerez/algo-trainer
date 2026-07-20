"""Figures for all five phases.

Renders through the Agg backend and writes into `output/`, so the whole pipeline
runs headless (CI, WSL, a box with no display).

Colour is assigned by *role* and fixed across every figure - the estimate is always
blue, the wrong/failing thing always red, the truth always green, the secondary
comparison always gold. A reader who learns the mapping on figure 1 keeps it for
figure 5. Every series also carries a distinct marker or dash pattern, so the
figures survive greyscale printing and red-green colour blindness, where the
gold/green pair is otherwise close.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import phase3_inverse as p3
import phase4_anomaly as p4
from phase2_calibrate import calibrate, qq_points, residuals

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

BLUE = '#2b6cb0'      # the estimate / the correct method
RED = '#c53030'       # the wrong method, or a detected fault
GREEN = '#38a169'     # ground truth
GOLD = '#b7791f'      # secondary comparison
GRAY = '#718096'      # reference lines, de-emphasised context


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def _path(name):
    return os.path.join(_ensure_output_dir(), name)


def _style(ax, title=None, xlabel=None, ylabel=None, legend=True):
    """Recessive grid and spines, so the data is the most prominent ink."""
    if title:
        ax.set_title(title, fontsize=10.5, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.22, lw=0.7)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8.5)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, framealpha=0.9)
    return ax


# ------------------------------------------------------------------- phase 1

def plot_eda(datasets, path=None):
    """One column per dataset: the fit, its residuals vs T, and their histogram.

    Laying the clean, heteroscedastic and outlier-contaminated sets side by side is
    the point - the top row looks nearly identical in all three, and only the
    residual rows reveal the difference. That is the argument for looking at
    residuals rather than at fits.
    """
    path = path or _path('phase1_eda.png')
    fig, axes = plt.subplots(3, len(datasets), figsize=(4.6 * len(datasets), 10.5))
    if len(datasets) == 1:
        axes = axes.reshape(3, 1)

    for col, (name, T, r, report) in enumerate(datasets):
        ax = axes[0, col]
        ax.plot(T, r, 'o', color=BLUE, ms=4, alpha=0.75, label='readings')
        grid = np.linspace(T.min(), T.max(), 2)
        ax.plot(grid, report.slope * grid + report.intercept, '-', color=RED, lw=2,
                label=f'fit: {report.slope:.3f}T{report.intercept:+.3f}')
        _style(ax, f'{name}\nR2 = {report.r2:.5f}', 'true temperature T (C)', 'reading r')

        ax = axes[1, col]
        ax.axhline(0, color=GRAY, lw=1, ls='--')
        ax.plot(T, report.residuals, 'o', color=BLUE, ms=4, alpha=0.75,
                label='residual')
        if len(report.outlier_idx):
            ax.plot(T[report.outlier_idx], report.residuals[report.outlier_idx], 'o',
                    mfc='none', mec=RED, ms=11, mew=2, label='flagged outlier')
        _style(ax, f'residuals vs T   (Breusch-Pagan p = {report.heteroscedasticity_p:.2g})',
               'true temperature T (C)', 'residual')

        ax = axes[2, col]
        ax.hist(report.residuals, bins=15, color=BLUE, alpha=0.75, edgecolor='white',
                density=True, label='residuals')
        xs = np.linspace(report.residuals.min(), report.residuals.max(), 200)
        ax.plot(xs, stats.norm.pdf(xs, 0, report.sigma_hat), '-', color=GREEN, lw=2,
                label=f'N(0, {report.sigma_hat:.3f}$^2$)')
        _style(ax, f'residual histogram   (Shapiro-Wilk p = {report.normality_p:.2g})',
               'residual', 'density')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- phase 2

def plot_calibration_diagnostics(T, r, params, coverage=None, path=None):
    """The standard four-panel regression diagnostic."""
    path = path or _path('phase2_diagnostics.png')
    resid = residuals(T, r, params)
    fitted = params.predict_reading(T)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))

    ax = axes[0, 0]
    ax.plot(T, r, 'o', color=BLUE, ms=4, alpha=0.75, label='calibration data')
    grid = np.linspace(T.min(), T.max(), 200)
    ax.plot(grid, params.predict_reading(grid), '-', color=RED, lw=2,
            label=f'MLE fit  a={params.a:.4f}, b={params.b:+.4f}')
    _style(ax, f'Calibration fit   (R2 = {params.r2:.5f})',
           'true temperature T (C)', 'reading r')

    ax = axes[0, 1]
    ax.axhline(0, color=GRAY, lw=1, ls='--')
    for mult, style in ((2, ':'), (3, '-.')):
        for sign in (1, -1):
            ax.axhline(sign * mult * params.sigma, color=GRAY, lw=0.9, ls=style,
                       label=f'{mult} sigma' if sign == 1 else None)
    ax.plot(fitted, resid, 'o', color=BLUE, ms=4, alpha=0.75, label='residual')
    _style(ax, 'Residuals vs fitted   (want: flat, no funnel)',
           'fitted reading', 'residual')

    ax = axes[1, 0]
    theoretical, sample = qq_points(resid)
    lims = [min(theoretical.min(), sample.min()), max(theoretical.max(), sample.max())]
    ax.plot(lims, lims, '-', color=GREEN, lw=1.6, label='exactly Gaussian')
    ax.plot(theoretical, sample, 'o', color=BLUE, ms=4, alpha=0.8, label='residuals')
    _style(ax, 'QQ-plot   (want: points on the line)',
           'theoretical quantile', 'sample quantile')

    ax = axes[1, 1]
    if coverage is not None:
        names = ['a (gain)', 'b (offset)']
        vals = [coverage[0], coverage[1]]
        bars = ax.bar(names, vals, color=[BLUE, GOLD], width=0.5, zorder=3)
        ax.axhline(0.95, color=GREEN, lw=1.8, ls='--', label='nominal 95%', zorder=4)
        ax.axhline(0.90, color=RED, lw=1.5, ls=':', label='project gate 90%', zorder=4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f'{v:.1%}',
                    ha='center', fontsize=9.5, color='#1a202c')
        ax.set_ylim(0.85, 1.0)
        _style(ax, 'CI coverage over repeated experiments', None, 'fraction containing truth')
    else:
        ax.axis('off')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- phase 3

def plot_inverse_prediction(params, mc_points=None, path=None):
    """Inverse prediction band, and the two error-propagation formulas compared."""
    path = path or _path('phase3_inverse.png')
    r_grid, T_hat, sigma_T, sigma_diag, ci = p3.uncertainty_profile(params)
    t_sd = np.sqrt(params.sxx / params.n)
    cal_lo = params.predict_reading(params.t_mean - t_sd)
    cal_hi = params.predict_reading(params.t_mean + t_sd)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # The literal deliverable: T_hat +- CI over a range of readings. The band is
    # genuinely invisible at this aspect ratio - +-0.73 C on a 140 C axis is a third
    # of a pixel - which is itself the finding, so the panel below plots the band's
    # width on its own axis rather than pretending the band can be seen here.
    ax = axes[0, 0]
    ax.fill_between(r_grid, ci[0], ci[1], color=BLUE, alpha=0.35,
                    label='95% prediction interval')
    ax.plot(r_grid, T_hat, '-', color=BLUE, lw=2, label=r'$\hat{T} = (r-b)/a$')
    ax.axvspan(cal_lo, cal_hi, color=GREEN, alpha=0.12,
               label=r'$\pm 1$ sd of calibration T')
    ax.annotate(f'band is $\\pm${np.max(ci[1] - T_hat):.2f} C at its widest\n'
                f'- too thin to see at this scale',
                xy=(0.04, 0.80), xycoords='axes fraction', fontsize=8, color=GRAY)
    _style(ax, r'Inverse prediction: $\hat{T} \pm$ 95% CI', 'new reading r',
           r'estimated temperature $\hat{T}$ (C)')

    # Same band, plotted as a width so it can actually be read.
    ax = axes[0, 1]
    half = (ci[1] - ci[0]) / 2
    ax.fill_between(T_hat, -half, half, color=BLUE, alpha=0.30,
                    label='95% prediction interval')
    ax.axhline(0, color=GRAY, lw=1, ls='--')
    ax.axvspan(params.t_mean - t_sd, params.t_mean + t_sd, color=GREEN, alpha=0.12,
               label=r'$\pm 1$ sd of calibration T')
    ax.axvline(params.t_mean, color=GREEN, lw=1.6,
               label=f'calibration centroid ({params.t_mean:.1f} C)')
    ax.set_ylim(-1.45 * half.max(), 1.45 * half.max())   # headroom for the legend
    _style(ax, 'The same interval, drawn at its own scale',
           r'$\hat{T}$ (C)', r'CI about $\hat{T}$ (C)')
    ax.legend(fontsize=8, loc='lower center', ncol=3, framealpha=0.95)

    # Parameter-only uncertainty: the reading-noise floor is removed so the two
    # formulas can be told apart at all. With it included both are ~0.36 and the
    # difference shrinks to a 6% detail (see `predict_temperature`'s `n_average`).
    ax = axes[1, 0]
    _, s_full, _ = p3.predict_temperature(r_grid, params, include_reading_noise=False)
    _, s_diag = p3.predict_temperature_diagonal(r_grid, params,
                                                include_reading_noise=False)
    ax.plot(T_hat, s_full, '-', color=BLUE, lw=2.2,
            label=r'full: $J\Sigma J^\top$  (correct)')
    ax.plot(T_hat, s_diag, '--', color=RED, lw=2.2, label='diagonal-only (wrong)')
    if mc_points is not None:
        T_mc, s_mc = mc_points
        ax.plot(T_mc, s_mc, 'o', color=GREEN, ms=8, mew=1.6, mfc='none',
                label='Monte Carlo (truth)')
    ax.axvline(0, color=GRAY, lw=1, ls=':')
    y_at_zero = float(np.interp(0.0, T_hat, s_full))
    ax.annotate('agree only here,\n' r'at $\hat{T}=0$', xy=(0, y_at_zero),
                xytext=(26, y_at_zero - 0.028), fontsize=8, color=GRAY, ha='center',
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=0.9,
                                connectionstyle='arc3,rad=0.25'))
    _style(ax, 'Why the cross term matters (calibration term only)',
           r'$\hat{T}$ (C)', r'$\sigma_T$ from $a,b$ alone (C)')

    ax = axes[1, 1]
    ratio = s_diag / s_full
    ax.axhline(1.0, color=GREEN, lw=1.8, ls='--', label='correct')
    ax.plot(T_hat, ratio, '-', color=RED, lw=2.2, label='diagonal / full')
    ax.fill_between(T_hat, 1.0, ratio, where=ratio >= 1, color=RED, alpha=0.15,
                    label='over-states the error')
    ax.fill_between(T_hat, 1.0, ratio, where=ratio < 1, color=GOLD, alpha=0.30,
                    label='UNDER-states it (the dangerous half)')
    _style(ax, 'Error of the diagonal-only formula', r'$\hat{T}$ (C)',
           'ratio to the correct value')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- phase 4

def plot_anomalies(T, r, labels, params, z, thr_per, thr_stream, path=None):
    """z-scores over the stream, both thresholds, and the resulting detections."""
    path = path or _path('phase4_anomaly.png')
    idx = np.arange(len(z))
    det = np.abs(z) > thr_stream
    fp_per = (np.abs(z) > thr_per) & ~labels

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # No connecting line: consecutive readings are at unrelated temperatures, so a
    # line between them would draw a sawtooth that means nothing.
    ax = axes[0]
    ax.plot(idx, r, 'o', color=BLUE, ms=3.6, label='reading', zorder=2)
    ax.plot(idx[labels], r[labels], 'o', mfc='none', mec=GREEN, ms=12, mew=2,
            label='injected anomaly (truth)', zorder=3)
    ax.plot(idx[det], r[det], 'x', color=RED, ms=9, mew=2.2, label='detected', zorder=4)
    ax.set_ylim(r.min() - 4, r.max() + 12)
    _style(ax, 'Sensor stream', None, 'reading r')
    ax.legend(fontsize=8, ncol=3, loc='upper center', framealpha=0.9)

    # Symlog: the +-22 sigma spikes and the ~2.6-4.1 threshold band differ by an
    # order of magnitude, and on a linear axis the thresholds collapse into one line.
    ax = axes[1]
    ax.axhline(0, color=GRAY, lw=0.9)
    for sign in (1, -1):
        ax.axhline(sign * thr_per, color=GOLD, lw=1.5, ls=':',
                   label=f'per-reading 1%: |z| > {thr_per:.2f}' if sign == 1 else None)
        ax.axhline(sign * thr_stream, color=RED, lw=1.7, ls='--',
                   label=f'stream-level (Sidak): |z| > {thr_stream:.2f}' if sign == 1 else None)
    ax.plot(idx, z, 'o', color=BLUE, ms=3.6, label='z-score', zorder=2)
    ax.plot(idx[labels], z[labels], 'o', mfc='none', mec=GREEN, ms=12, mew=2,
            label='injected anomaly (truth)', zorder=3)
    if fp_per.any():
        ax.plot(idx[fp_per], z[fp_per], 's', mfc='none', mec=GOLD, ms=11, mew=2,
                label=f'false alarms at the 1% threshold ({int(fp_per.sum())})', zorder=4)
    ax.set_yscale('symlog', linthresh=5.0)
    ax.set_yticks([-20, -10, -5, 0, 5, 10, 20])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _style(ax, 'Standardized residuals (symlog): the per-reading threshold cries wolf, '
               'the stream-level one does not', 'stream index', 'z-score')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_drift(T, r, params, true_onset, cusum_k, cusum_h, windows, path=None):
    """CUSUM path and windowed-refit offset estimates on the strong-drift stream."""
    path = path or _path('phase4_drift.png')
    z = p4.standardized_residual(r, T, params)
    thr = p4.anomaly_threshold(0.01, n_tests=len(z))
    z_clean = np.where(np.abs(z) > thr, 0.0, z)
    s_pos, s_neg = p4.cusum_paths(z_clean, k=cusum_k)
    onset = p4.cusum_drift(z, k=cusum_k, h=cusum_h, suppress_above=thr)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # Log y: the statistic runs from ~0 in control to ~265 once the drift takes
    # hold, and on a linear axis the whole in-control region and the threshold
    # crossing - the only parts that matter - are squashed against the x-axis.
    ax = axes[0]
    ax.axhline(cusum_h, color=RED, lw=1.7, ls='--', label=f'threshold h = {cusum_h:.2f}')
    ax.plot(s_pos, '-', color=BLUE, lw=1.8, label=r'CUSUM $S^+$ (upward shift)')
    ax.plot(s_neg, '-', color=GOLD, lw=1.4, alpha=0.85, label=r'CUSUM $S^-$ (downward)')
    ax.axvline(true_onset, color=GREEN, lw=2, ls='-', alpha=0.85,
               label=f'true drift onset ({true_onset})')
    if onset is not None:
        ax.axvline(onset, color=RED, lw=2, ls=':',
                   label=f'CUSUM alarm ({onset}, {onset - true_onset:+d} samples)')
    ax.set_yscale('symlog', linthresh=1.0)
    ax.set_ylim(0, max(s_pos.max(), s_neg.max()) * 2.5)   # both arms are >= 0
    _style(ax, 'CUSUM accumulates what a pointwise test cannot see (symlog)', None,
           'CUSUM statistic')

    ax = axes[1]
    ends = [w['end'] for w in windows]
    bs = np.array([w['b'] for w in windows])
    ses = np.array([w['se_b'] for w in windows])
    flagged = np.array([w['shift_b'] for w in windows])

    ax.axhline(params.b, color=GREEN, lw=1.8, ls='--', label='calibration offset b')
    ax.fill_between([min(ends), max(ends)], params.ci_b[0], params.ci_b[1],
                    color=GREEN, alpha=0.15, label='calibration 95% CI')
    ax.errorbar(np.array(ends)[~flagged], bs[~flagged], yerr=1.96 * ses[~flagged],
                fmt='o', color=BLUE, ms=5, capsize=3, lw=1.3, label='window fit: no shift')
    if flagged.any():
        ax.errorbar(np.array(ends)[flagged], bs[flagged], yerr=1.96 * ses[flagged],
                    fmt='s', color=RED, ms=6, capsize=3, lw=1.5,
                    label='window fit: shift detected')
    ax.axvline(true_onset, color=GREEN, lw=2, alpha=0.85)
    _style(ax, 'Windowed refit of the offset b (error bars = 95% CI)',
           'stream index (window end)', 'estimated offset b')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ------------------------------------------------------------------- phase 5

def plot_online(history, ns, widths, slope, batch_params, path=None):
    """Parameter traces with shrinking CIs, and the 1/sqrt(n) rate on log-log."""
    path = path or _path('phase5_online.png')
    hs = [h for h in history if np.isfinite(h['se_a'])]
    n_axis = np.array([h['n'] for h in hs])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for ax, key, truth, label in ((axes[0], 'a', 1.05, 'gain a'),
                                  (axes[1], 'b', -2.3, 'offset b')):
        est = np.array([h[key] for h in hs])
        se = np.array([h[f'se_{key}'] for h in hs])
        tcrit = stats.t.ppf(0.975, np.maximum(n_axis - 2, 1))
        ax.fill_between(n_axis, est - tcrit * se, est + tcrit * se, color=BLUE,
                        alpha=0.22, label='95% CI')
        ax.plot(n_axis, est, '-', color=BLUE, lw=1.8, label='online posterior mean')
        ax.axhline(truth, color=GREEN, lw=1.8, ls='--', label=f'true {key} = {truth}')
        ax.axhline(getattr(batch_params, key), color=RED, lw=1.2, ls=':',
                   label='batch fit on all data')
        ax.set_xscale('log')
        _style(ax, f'{label}: estimate and CI vs n', 'observations n', label)

    # Anchor both reference lines on the *fitted* region's centroid, not on the
    # n=5 point. The smallest-n widths are erratic and still carry the Student-t
    # transient, so anchoring there offsets both lines above the data and makes a
    # correct fit look wrong.
    ax = axes[2]
    fit_region = ns >= 20
    log_n, log_w = np.log(ns[fit_region]), np.log(widths[fit_region])
    n_c, w_c = np.exp(log_n.mean()), np.exp(log_w.mean())

    ax.loglog(ns, widths, 'o', color=BLUE, ms=4, alpha=0.8, label='CI half-width')
    ax.loglog(ns, w_c * (ns / n_c) ** -0.5, '--', color=GREEN, lw=2,
              label=r'theory: $n^{-1/2}$')
    ax.loglog(ns, w_c * (ns / n_c) ** slope, '-', color=RED, lw=1.4,
              label=f'fitted slope = {slope:.3f}')
    ax.axvspan(20, ns.max(), color=GRAY, alpha=0.10, label='region used for the fit')
    _style(ax, 'CI width shrinks as $1/\\sqrt{n}$   (n=400 set, random order)',
           'observations n (log)', 'CI half-width for a (log)')

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
