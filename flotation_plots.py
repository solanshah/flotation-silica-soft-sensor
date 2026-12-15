"""
flotation_plots.py - matplotlib figures shared by stage2_pipeline.py and app.py
Every function returns a matplotlib Figure (the caller shows or saves it).
"""
import matplotlib
matplotlib.use("Agg")  # safe for servers / scripts; Streamlit renders via st.pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import flotation_core as fc

BLUE, ORANGE, GREEN, RED, GREY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(alpha=0.3)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=11)


def fig_quality_timeline(hourly):
    """Hourly lab silica coloured by label quality; shows the 12-day data gap."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ok = hourly["label_ok"]
    ax.scatter(hourly.index[ok], hourly.loc[ok, fc.TARGET], s=4, c=BLUE, label="genuine lab assay")
    m = hourly["label_interpolated"]
    ax.scatter(hourly.index[m], hourly.loc[m, fc.TARGET], s=6, c=ORANGE, label="interpolated label (removed)")
    m = hourly["label_frozen"]
    ax.scatter(hourly.index[m], hourly.loc[m, fc.TARGET], s=6, c=RED, label="frozen / stale label (removed)")
    gaps = hourly.index.to_series().diff()
    for t, g in gaps[gaps > pd.Timedelta(hours=1)].items():
        ax.axvspan(t - g, t, color=GREY, alpha=0.25)
        ax.annotate("data gap", (t - g / 2, ax.get_ylim()[1] * 0.92), ha="center", fontsize=8)
    _style(ax, "Date (2017)", "% SiO2 in concentrate", "Hourly lab silica and label-quality screening")
    ax.legend(loc="upper right", fontsize=8, markerscale=2)
    fig.tight_layout()
    return fig


def fig_parity(y_true, y_pred, title="Parity plot (test set)"):
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    lo = float(min(np.min(y_true), np.min(y_pred))) - 0.2
    hi = float(max(np.max(y_true), np.max(y_pred))) + 0.2
    ax.scatter(y_true, y_pred, s=10, alpha=0.5, c=BLUE)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="ideal (y = x)")
    m = fc.metrics(y_true, y_pred)
    ax.text(0.04, 0.95, f"R2 = {m['R2']:.2f}\nRMSE = {m['RMSE']:.2f} pts\nMAE = {m['MAE']:.2f} pts",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _style(ax, "Measured % SiO2 (lab)", "Predicted % SiO2", title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def fig_residuals(y_true, y_pred, title="Residual diagnostics (test set)"):
    res = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].scatter(y_pred, res, s=10, alpha=0.5, c=BLUE)
    axes[0].axhline(0, color="k", lw=1)
    _style(axes[0], "Predicted % SiO2", "Residual (measured - predicted), pts", "Residual vs predicted")
    axes[1].hist(res, bins=30, color=BLUE, alpha=0.8)
    axes[1].axvline(0, color="k", lw=1)
    _style(axes[1], "Residual, pts", "Count", f"Residual distribution (mean {res.mean():+.2f}, sd {res.std():.2f})")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def fig_timeseries(y_true, y_pred, title="Test period: measured vs predicted"):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(y_true.index, y_true.values, ".", ms=3, c=GREY, label="measured (lab)")
    ax.plot(y_true.index, np.asarray(y_pred), "-", lw=1, c=ORANGE, label="predicted")
    _style(ax, "Date", "% SiO2 in concentrate", title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_importance(imp, title="Grouped permutation importance (test set)"):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    d = imp.iloc[::-1]
    ax.barh(d["group"], d["rmse_increase"], xerr=d["std"], color=BLUE, alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    _style(ax, "Increase in test RMSE when group is shuffled (pts of SiO2)", None, title)
    fig.tight_layout()
    return fig


SWEEP_LABELS = {
    "Amina Flow": "Amina flow (m3/h, dataset label)",
    "Starch Flow": "Starch flow (m3/h, dataset label)",
    "Ore Pulp pH": "Ore pulp pH",
    "Ore Pulp Flow": "Ore pulp flow (t/h)",
    "Ore Pulp Density": "Ore pulp density (t/m3)",
    "% Silica Feed": "Silica in feed (%)",
    "% Iron Feed": "Iron in feed (%)",
    "AVG_LEVEL": "Mean froth level (mm)",
    "AVG_AIR": "Mean air flow per column (Nm3/h)",
}


def fig_sweeps(curves, ncols=3, title="Model-implied sensitivity (partial dependence, common y-scale)"):
    """curves: list of dicts {feature, grid, series:{label: yvalues}}"""
    n = len(curves)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows), squeeze=False)
    colors = [BLUE, ORANGE, GREEN]
    for ax in axes.ravel():
        ax.axis("off")
    allv = np.concatenate([np.asarray(v) for c in curves for v in c["series"].values()])
    mid = 0.5 * (allv.min() + allv.max())
    half = max(0.6 * (allv.max() - allv.min()), 0.3)   # SAME y-scale in every panel
    for ax, c in zip(axes.ravel(), curves):
        ax.axis("on")
        for i, (lab, yv) in enumerate(c["series"].items()):
            ax.plot(c["grid"], yv, "-o", ms=2.5, c=colors[i % 3], label=lab)
        ax.set_ylim(mid - half, mid + half)
        _style(ax, SWEEP_LABELS.get(c["feature"], c["feature"]), "Predicted % SiO2")
        if len(c["series"]) > 1:
            ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def fig_one_sweep(feature, grid, yvals, current_x=None, current_y=None, title=None):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(grid, yvals, "-o", ms=3, c=BLUE)
    if current_x is not None:
        ax.axvline(current_x, color=RED, ls="--", lw=1, label="your input")
        if current_y is not None:
            ax.plot([current_x], [current_y], "o", c=RED)
        ax.legend(fontsize=8)
    _style(ax, SWEEP_LABELS.get(feature, feature), "Predicted % SiO2", title)
    fig.tight_layout()
    return fig


def fig_delay(delay_df, persistence=None):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(delay_df["lag_h"], delay_df["R2"], "-o", c=BLUE, label="Model B (process + lab)")
    if persistence is not None:
        ax.plot(persistence["lag_h"], persistence["R2"], "--s", c=GREY, label="persistence (repeat last assay)")
    ax.axhline(0, color="k", lw=0.8)
    _style(ax, "Age of last available lab assay (hours)", "Test R2", "Value of the lab assay decays with its age")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_comparison(table, title="Test-set comparison"):
    t = table.copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    cols = [GREY, BLUE, BLUE, BLUE, ORANGE, ORANGE][: len(t)]
    axes[0].barh(t["Model"], t["Test R2"], color=cols)
    axes[0].axvline(0, color="k", lw=1)
    _style(axes[0], "Test R2", None, "R2 (higher is better)")
    axes[1].barh(t["Model"], t["Test RMSE"], color=cols)
    _style(axes[1], "Test RMSE (pts of SiO2)", None, "RMSE (lower is better)")
    for ax in axes:
        ax.invert_yaxis()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def fig_process_diagram():
    """Block diagram of the system boundary: reverse cationic flotation of iron ore."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, y, w, h, text, fc_="#e8f1fa", ec="#1f77b4", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc_, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2, style="-|>", color="k", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.4, ls=ls))

    box(0.1, 1.5, 2.0, 1.0, "Ground ore pulp\nhematite (Fe2O3) +\nquartz (SiO2) + water\n\n% Fe, % SiO2 in feed\npulp flow, density")
    box(2.7, 1.5, 2.2, 1.0, "Conditioning\npH modifier (pH 9-11)\nstarch (depressant)\namine (collector)", fc_="#fff4e5", ec="#ff7f0e")
    box(5.5, 1.2, 2.4, 1.6, "7 flotation columns\n(in series)\n\nair flow per column\nfroth level per column", fc_="#eaf6ea", ec="#2ca02c")
    box(8.5, 2.9, 2.3, 0.85, "Froth overflow = TAILINGS\nquartz carried by bubbles", fc_="#f2f2f2", ec="#7f7f7f")
    box(8.5, 0.25, 2.3, 1.0, "Underflow = IRON CONCENTRATE\n% SiO2 by LAB assay\n(hourly, delayed)", fc_="#fdeaea", ec="#d62728")
    arrow(2.1, 2.0, 2.7, 2.0)
    arrow(4.9, 2.0, 5.5, 2.0)
    arrow(7.9, 2.4, 8.5, 3.3)
    arrow(7.9, 1.6, 8.5, 0.9)
    ax.text(5.5, 3.55, "SYSTEM BOUNDARY: conditioned feed -> concentrate assay", ha="center", fontsize=9, style="italic")
    ax.add_patch(FancyBboxPatch((0.0, 0.05), 8.2, 3.75, boxstyle="round,pad=0.02", fc="none", ec="#7f7f7f", lw=1, ls="--"))
    ax.text(5.5, 0.35, "Soft sensor: predicts the concentrate assay from these online variables\n(+ optionally the last lab result)", ha="center", fontsize=8.5, color="#1f77b4")
    fig.tight_layout()
    return fig


def fig_leaderboard(board, title="Model leaderboard (sorted by cross-validated RMSE)"):
    """board: DataFrame with Model, CV RMSE, Test RMSE, Test R2 (any number of rows)."""
    t = board.sort_values("CV RMSE").reset_index(drop=True)
    n = len(t)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.33 * n + 1.8), sharey=True)
    colors = [GREY if "Mean predictor" in m else (ORANGE if "tuned" in m else BLUE) for m in t["Model"]]
    axes[0].barh(t["Model"], t["CV RMSE"], color=colors)
    axes[1].barh(t["Model"], t["Test RMSE"], color=colors)
    ref = t.loc[t["Model"].str.contains("Mean predictor"), ["CV RMSE", "Test RMSE"]]
    for ax, col in zip(axes, ("CV RMSE", "Test RMSE")):
        if len(ref):
            ax.axvline(float(ref[col].iloc[0]), color="k", ls="--", lw=1, label="mean predictor")
        lo = max(0.0, t[col].min() * 0.85)
        hi = t[col].max() * 1.03
        if len(ref):
            cap = 1.35 * float(ref[col].iloc[0])      # keep one unstable model from squashing the rest
            if hi > cap:
                hi = cap
                for i, v in enumerate(t[col]):
                    if v > cap:
                        ax.text(cap, i, f" {v:.1f} (off scale)", va="center", ha="right", fontsize=7, color="white")
        ax.set_xlim(lo, hi)
        _style(ax, col + " (pts of SiO2)", None, "Cross-validation (train period)" if col == "CV RMSE" else "Final test set")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(title + "  [grey = zero-skill, orange = tuned, blue = preset]", fontsize=10)
    fig.tight_layout()
    return fig
