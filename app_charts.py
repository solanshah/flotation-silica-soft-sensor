"""
app_charts.py - interactive Plotly figures for the Stage 3 dashboard.
(The matplotlib figures in flotation_plots.py stay in use for the Stage 2 report.)
Every function returns a plotly Figure; colours are transparent-background friendly so
they follow the Streamlit light / dark theme.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import flotation_core as fc

TEAL, INDIGO, AMBER, RED, GREEN, GREY = "#a78bfa", "#2dd4bf", "#fbbf24", "#fb7185", "#4ade80", "#94a3b8"
GRID = "rgba(128,128,128,0.18)"

SWEEP_LABELS = {
    "Amina Flow": "Amina flow (m3/h)",
    "Starch Flow": "Starch flow (m3/h)",
    "Ore Pulp pH": "Ore pulp pH",
    "Ore Pulp Flow": "Ore pulp flow (t/h)",
    "Ore Pulp Density": "Pulp density (t/m3)",
    "% Silica Feed": "Silica in feed (%)",
    "% Iron Feed": "Iron in feed (%)",
    "AVG_LEVEL": "Mean froth level (mm)",
    "AVG_AIR": "Mean air flow (Nm3/h)",
}


def _base(fig, title=None, height=380):
    fig.update_layout(
        title=dict(text=title, x=0.0, font=dict(size=15, family="Inter, sans-serif")) if title else None,
        height=height, margin=dict(l=10, r=10, t=55 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


# --------------------------------------------------------------------------
# Live prediction widgets
# --------------------------------------------------------------------------
def gauge(pred, limit, rmse):
    top = float(max(6.0, pred * 1.25, limit * 1.6))
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred,
        number=dict(suffix=" %", valueformat=".2f", font=dict(size=46, family="JetBrains Mono, monospace")),
        delta=dict(reference=limit, valueformat="+.2f", increasing=dict(color=RED), decreasing=dict(color=GREEN),
                   suffix=" vs limit"),
        gauge=dict(
            axis=dict(range=[0, top], tickwidth=1),
            bar=dict(color=TEAL, thickness=0.28),
            steps=[dict(range=[0, limit], color="rgba(74,222,128,0.22)"),
                   dict(range=[limit, top], color="rgba(251,113,133,0.22)")],
            threshold=dict(line=dict(color=RED, width=4), thickness=0.85, value=limit),
        ),
        title=dict(text="Predicted % SiO2 in concentrate", font=dict(size=14)),
    ))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def distribution(y_hist, pred, rmse):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=y_hist, nbinsx=40, marker_color=GREY, opacity=0.65, name="historical hours"))
    fig.add_vrect(x0=pred - rmse, x1=pred + rmse, fillcolor=TEAL, opacity=0.18, line_width=0)
    fig.add_vline(x=pred, line_color=TEAL, line_width=3, annotation_text=f"prediction {pred:.2f}",
                  annotation_position="top")
    _base(fig, "Where this prediction sits among the training hours", 260)
    fig.update_xaxes(title="% SiO2 in concentrate (lab)")
    fig.update_yaxes(title="hours")
    fig.update_layout(showlegend=False)
    return fig


def one_sweep(feature, grid, yvals, current_x, current_y, rmse):
    fig = go.Figure()
    yv = np.asarray(yvals)
    fig.add_trace(go.Scatter(x=grid, y=yv + rmse, mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=grid, y=yv - rmse, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(167,139,250,0.16)", hoverinfo="skip", name="+/- typical error"))
    fig.add_trace(go.Scatter(x=grid, y=yv, mode="lines+markers", line=dict(color=TEAL, width=3),
                             marker=dict(size=5), name="model response",
                             hovertemplate="%{x:.3g}<br>predicted %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=[current_x], y=[current_y], mode="markers",
                             marker=dict(color=RED, size=13, line=dict(color="white", width=2)),
                             name="your input"))
    _base(fig, None, 330)
    fig.update_xaxes(title=SWEEP_LABELS.get(feature, feature))
    fig.update_yaxes(title="Predicted % SiO2")
    return fig


# --------------------------------------------------------------------------
# Model diagnostics
# --------------------------------------------------------------------------
def parity(y, p, title):
    y = pd.Series(y)
    p = np.asarray(p)
    m = fc.metrics(y, p)
    lo, hi = float(min(y.min(), p.min()) - 0.2), float(max(y.max(), p.max()) + 0.2)
    stamp = y.index.strftime("%d %b %H:%M") if isinstance(y.index, pd.DatetimeIndex) else y.index.astype(str)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.values, y=p, mode="markers", name="test hours", customdata=stamp,
                             marker=dict(color=TEAL, size=7, opacity=0.55),
                             hovertemplate="%{customdata}<br>measured %{x:.2f}<br>predicted %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=GREY, dash="dash"),
                             name="ideal (y = x)"))
    fig.add_annotation(xref="paper", yref="paper", x=0.02, y=0.98, showarrow=False, align="left",
                       text=f"R2 = {m['R2']:.2f}<br>RMSE = {m['RMSE']:.2f} pts<br>MAE = {m['MAE']:.2f} pts",
                       bgcolor="rgba(128,128,128,0.15)", bordercolor="rgba(128,128,128,0.4)", borderpad=6)
    _base(fig, title, 400)
    fig.update_xaxes(title="Measured % SiO2 (lab)", range=[lo, hi])
    fig.update_yaxes(title="Predicted % SiO2", range=[lo, hi])
    return fig


def timeseries(y, p, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="markers", marker=dict(color=GREY, size=5),
                             name="measured (lab)"))
    fig.add_trace(go.Scatter(x=y.index, y=np.asarray(p), mode="lines", line=dict(color=AMBER, width=2),
                             name="predicted"))
    _base(fig, title, 400)
    fig.update_xaxes(rangeslider_visible=True, title="Date (2017)")
    fig.update_yaxes(title="% SiO2 in concentrate")
    return fig


def residuals(y, p, title):
    res = np.asarray(y) - np.asarray(p)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Residual vs predicted",
                                                        f"Distribution (mean {res.mean():+.2f}, sd {res.std():.2f})"))
    fig.add_trace(go.Scatter(x=np.asarray(p), y=res, mode="markers",
                             marker=dict(color=TEAL, size=6, opacity=0.5), showlegend=False,
                             hovertemplate="predicted %{x:.2f}<br>residual %{y:+.2f}<extra></extra>"), row=1, col=1)
    fig.add_hline(y=0, line_color=GREY, row=1, col=1)
    fig.add_trace(go.Histogram(x=res, nbinsx=35, marker_color=INDIGO, opacity=0.8, showlegend=False), row=1, col=2)
    fig.add_vline(x=0, line_color=GREY, row=1, col=2)
    _base(fig, title, 360)
    fig.update_xaxes(title_text="Predicted % SiO2", row=1, col=1)
    fig.update_yaxes(title_text="Measured - predicted (pts)", row=1, col=1)
    fig.update_xaxes(title_text="Residual (pts)", row=1, col=2)
    fig.update_yaxes(title_text="Hours", row=1, col=2)
    return fig


def importance(imp, title):
    d = imp.iloc[::-1]
    fig = go.Figure(go.Bar(x=d["rmse_increase"], y=d["group"], orientation="h",
                           error_x=dict(type="data", array=d["std"], color=GREY),
                           marker_color=[TEAL if v > 0.002 else GREY for v in d["rmse_increase"]],
                           hovertemplate="%{y}<br>RMSE rises by %{x:.3f} pts<extra></extra>"))
    _base(fig, title, 340)
    fig.update_xaxes(title="Increase in test RMSE when the group is shuffled (pts of SiO2)")
    fig.update_layout(showlegend=False)
    return fig


def sweeps(curves, ncols=3):
    n = len(curves)
    nrows = int(np.ceil(n / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, vertical_spacing=0.13, horizontal_spacing=0.06,
                        subplot_titles=[SWEEP_LABELS.get(c["feature"], c["feature"]) for c in curves])
    allv = np.concatenate([np.asarray(v) for c in curves for v in c["series"].values()])
    mid = 0.5 * (allv.min() + allv.max())
    half = max(0.6 * (allv.max() - allv.min()), 0.3)
    palette = [TEAL, INDIGO, AMBER]
    for k, c in enumerate(curves):
        r, col = divmod(k, ncols)
        for i, (lab, yv) in enumerate(c["series"].items()):
            fig.add_trace(go.Scatter(x=c["grid"], y=yv, mode="lines+markers", name=lab, legendgroup=lab,
                                     showlegend=(k == 0), line=dict(color=palette[i % 3], width=2.5),
                                     marker=dict(size=4),
                                     hovertemplate="%{x:.3g}<br>%{y:.2f} %<extra>" + lab + "</extra>"),
                          row=r + 1, col=col + 1)
        fig.update_yaxes(range=[mid - half, mid + half], row=r + 1, col=col + 1,
                         title_text="Predicted % SiO2" if col == 0 else None)
    _base(fig, None, 300 * nrows + 40)
    fig.update_annotations(font_size=12)
    return fig


def leaderboard(lb, title):
    t = lb.sort_values("CV RMSE", ascending=False).reset_index(drop=True)
    ref = t.loc[t["Model"].str.contains("Mean predictor")]
    cap = 1.5 * float(ref["CV RMSE"].iloc[0]) if len(ref) else float(t["CV RMSE"].max())
    cv = t["CV RMSE"].clip(upper=cap)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=t["Model"], x=cv, orientation="h", name="Cross-validation (train period)",
                         marker_color=INDIGO, customdata=t["CV RMSE"],
                         hovertemplate="%{y}<br>CV RMSE %{customdata:.3f}<extra></extra>"))
    fig.add_trace(go.Bar(y=t["Model"], x=t["Test RMSE"], orientation="h", name="Final test set",
                         marker_color=TEAL, hovertemplate="%{y}<br>test RMSE %{x:.3f}<extra></extra>"))
    if len(ref):
        fig.add_vline(x=float(ref["CV RMSE"].iloc[0]), line_dash="dash", line_color=GREY,
                      annotation_text="mean predictor", annotation_position="top")
    _base(fig, title, 120 + 26 * len(t))
    fig.update_layout(barmode="group", bargap=0.25)
    lo = max(0.0, float(min(t["CV RMSE"].min(), t["Test RMSE"].min())) * 0.85)
    fig.update_xaxes(title="RMSE (pts of SiO2), lower is better; bars beyond the cap are clipped", range=[lo, cap * 1.03])
    return fig


def delay(dl):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dl["lag_h"], y=dl["R2"], mode="lines+markers", name="Model B (process + lab)",
                             line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=dl["lag_h"], y=dl["persistence_R2"], mode="lines+markers",
                             name="persistence (repeat last assay)", line=dict(color=GREY, dash="dash")))
    fig.add_hline(y=0, line_color=GREY)
    _base(fig, "The value of the lab assay decays with its age", 360)
    fig.update_xaxes(title="Age of the last available lab assay (hours)")
    fig.update_yaxes(title="Test R2")
    return fig


def quality_timeline(hourly):
    y = hourly[fc.TARGET]
    fig = go.Figure()
    for mask, name, color in [(hourly["label_ok"], "genuine lab assay", TEAL),
                              (hourly["label_interpolated"], "interpolated label (removed)", AMBER),
                              (hourly["label_frozen"], "frozen / stale label (removed)", RED)]:
        fig.add_trace(go.Scattergl(x=hourly.index[mask], y=y[mask], mode="markers", name=name,
                                   marker=dict(size=4, color=color)))
    gaps = hourly.index.to_series().diff()
    for t, g in gaps[gaps > pd.Timedelta(hours=1)].items():
        fig.add_vrect(x0=t - g, x1=t, fillcolor=GREY, opacity=0.25, line_width=0,
                      annotation_text="data gap", annotation_position="top left")
    _base(fig, "Hourly lab silica and label-quality screening", 360)
    fig.update_yaxes(title="% SiO2 in concentrate")
    fig.update_xaxes(title="Date (2017)")
    return fig
