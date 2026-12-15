"""
app.py - Stage 3: interactive dashboard for the silica soft sensor (iron ore reverse flotation).

Run locally:   streamlit run app.py
Needs next to this file: flotation_core.py, app_charts.py, hourly_data.csv, model_config.json
Optional (model-comparison and lab-delay tabs): assets/*.csv
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import app_charts as ch
import flotation_core as fc

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "hourly_data.csv")
CONFIG = os.path.join(HERE, "model_config.json")
ASSETS = os.path.join(HERE, "assets")

MODEL_LABEL = {"gb": "Gradient Boosting", "rf": "Random Forest"}
SWEEP_FEATS = ["Amina Flow", "Starch Flow", "Ore Pulp pH", "Ore Pulp Flow", "Ore Pulp Density",
               "% Silica Feed", "% Iron Feed", "AVG_LEVEL", "AVG_AIR"]
OPT_A = "Model A: process sensors only"
OPT_B = "Model B: + last lab assay"
PRE_MED, PRE_HIST = "Plant median", "Historical hour"

st.set_page_config(page_title="Silica Soft Sensor | Iron Ore Flotation", page_icon="⚗️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    """<style>
.block-container{padding-top:2.2rem;max-width:1250px}
.hero{padding:30px 34px;border-radius:20px;margin-bottom:22px;color:#fff;
background:linear-gradient(120deg,#0f766e 0%,#2563eb 55%,#7c3aed 100%);box-shadow:0 10px 30px rgba(37,99,235,.25)}
.hero-title{font-size:2.15rem;font-weight:750;letter-spacing:-.02em;line-height:1.15;margin:0 0 8px 0}
.hero-sub{font-size:1.05rem;margin:0;opacity:.92;max-width:900px}
.badge{display:inline-block;padding:5px 13px;margin:14px 8px 0 0;border-radius:999px;
background:rgba(255,255,255,.18);font-size:.82rem;border:1px solid rgba(255,255,255,.25)}
.flow{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap;margin:6px 0 4px 0}
.node{flex:1 1 150px;border:1px solid rgba(128,128,128,.35);border-radius:14px;padding:14px 15px;
background:rgba(128,128,128,.07)}
.node b{display:block;margin-bottom:5px;font-size:.95rem}
.node span{font-size:.82rem;opacity:.85;line-height:1.35;display:block}
.node.tail{border-color:rgba(245,158,11,.7);background:rgba(245,158,11,.08)}
.node.conc{border-color:rgba(14,165,164,.8);background:rgba(14,165,164,.10)}
.node.cond{border-color:rgba(99,102,241,.7);background:rgba(99,102,241,.08)}
.arrow{align-self:center;font-size:1.5rem;opacity:.55}
.fork{display:flex;flex-direction:column;gap:10px;flex:1 1 190px}
.section-note{opacity:.75;font-size:.9rem}
</style>""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Backend: train the saved configuration once, cache everything
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the models on the plant data (20-40 s the first time)...")
def load_everything():
    hourly = fc.load_hourly(HOURLY)
    cfg = fc.load_model_config(CONFIG)
    S = {"hourly": hourly, "cfg": cfg, "quality": fc.quality_summary(hourly), "m": {}}
    data = {"A": fc.build_dataset(hourly, lab_lags=()), "B": fc.build_dataset(hourly, lab_lags=(1,))}
    for tag, (X, y) in data.items():
        Xtr, Xte, ytr, yte = fc.chronological_split(X, y)
        c = cfg[tag]
        model = fc.make_estimator(c["name"], c["params"], n_jobs=1).fit(Xtr, ytr)
        mlr = fc.make_estimator("mlr").fit(Xtr, ytr)
        mean = fc.make_estimator("mean").fit(Xtr, ytr)
        pred = model.predict(Xte)
        label = MODEL_LABEL.get(c["name"], c["name"])
        rows = []
        for nm, est in [("Mean predictor (zero skill)", mean), ("MLR (baseline)", mlr),
                        (f"{label} (tuned, deployed)", model)]:
            m = fc.metrics(yte, est.predict(Xte))
            rows.append({"Model": nm, "Test R2": m["R2"], "Test RMSE (pts)": m["RMSE"], "Test MAE (pts)": m["MAE"]})
        samp = Xtr.sample(min(300, len(Xtr)), random_state=0)
        S["m"][tag] = {
            "X": X, "y": y, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "model": model, "pred": pred,
            "label": label, "table": pd.DataFrame(rows), "metrics": fc.metrics(yte, pred),
            "mlr_r2": float(rows[1]["Test R2"]), "samp": samp, "median": Xtr.median(),
            "imp": fc.grouped_permutation_importance(model, Xte, yte, n_repeats=15),
            "hc": fc.hypothesis_check(model, samp),
        }
    curves = []
    for ft in SWEEP_FEATS:
        g = fc.feature_range(S["m"]["A"]["samp"], ft, n=15)
        curves.append({"feature": ft, "grid": g,
                       "series": {f"Model {t}": fc.sweep(S["m"][t]["model"], S["m"][t]["samp"], ft, g) for t in "AB"}})
    S["curves"] = curves
    Xall = data["A"][0]
    S["lo"], S["hi"] = Xall[fc.RAW_FEATURES].quantile(0.005), Xall[fc.RAW_FEATURES].quantile(0.995)
    yall = data["B"][1]
    S["lab_lo"], S["lab_hi"] = float(yall.quantile(0.005)), float(yall.quantile(0.995))
    return S


def read_asset(name):
    p = os.path.join(ASSETS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def label_of(col):
    u = fc.UNITS.get(col)
    return f"{col} [{u}]" if u else col


def step_for(lo, hi):
    return float(10 ** np.floor(np.log10(max(hi - lo, 1e-9) / 100.0)))


S = load_everything()
A, B = S["m"]["A"], S["m"]["B"]
Q = S["quality"]

# --------------------------------------------------------------------------
# Header and KPI strip
# --------------------------------------------------------------------------
st.markdown(
    f"""<div class="hero"><div class="hero-title">⚗️ Silica Soft Sensor for Iron Ore Froth Flotation</div>
<p class="hero-sub">Real-time estimate of the % SiO2 impurity in the iron concentrate from online process
measurements, with built-in engineering diagnostics.</p>
<span class="badge">Reverse cationic flotation</span><span class="badge">Hematite / quartz separation</span>
<span class="badge">{Q['hours_recorded']:,} hourly records</span><span class="badge">Stage 3 · Chemical Engineering ML project</span></div>""",
    unsafe_allow_html=True,
)
k1, k2, k3, k4 = st.columns(4)
with k1.container(border=True):
    st.metric("Hourly records used", f"{Q['hours_recorded']:,}", help="Built from 737,453 raw 20-second rows")
with k2.container(border=True):
    st.metric("Genuine lab labels", f"{Q['usable_labels']:,}",
              help=f"{Q['interpolated_labels']} interpolated and {Q['frozen_labels']} frozen labels were removed")
with k3.container(border=True):
    st.metric("Model A · test R²", f"{A['metrics']['R2']:.2f}", f"{A['metrics']['R2'] - A['mlr_r2']:+.2f} vs linear baseline",
              help="Process sensors only")
with k4.container(border=True):
    st.metric("Model B · test R²", f"{B['metrics']['R2']:.2f}", f"{B['metrics']['R2'] - B['mlr_r2']:+.2f} vs linear baseline",
              help="Process sensors + last lab assay")

# --------------------------------------------------------------------------
# 1. Introduction
# --------------------------------------------------------------------------
st.subheader("1 · The process and the system boundary")
intro_l, intro_r = st.columns([3, 2], gap="large")
with intro_l:
    st.markdown(
        """
**Process.** Ground ore pulp (hematite Fe2O3 + quartz SiO2 in water) is conditioned with a **pH modifier** (pH 9-11),
**starch** (depressant that keeps hematite wet) and **amine** (collector that makes quartz hydrophobic). In the
flotation columns air bubbles lift **quartz into the froth (tailings)**; the **iron concentrate leaves as underflow**.

**Problem.** The product quality, % SiO2 in the concentrate, is only known from a laboratory assay about once an hour,
and the answer arrives late. Operators cannot correct a drift they have not seen yet.

**ML task.** *Regression* soft sensor: estimate the concentrate % SiO2 every hour from feed grade, reagent flows,
pulp properties and the air flow and froth level of the 7 columns. ML is chosen over a first-principles flotation model
because kinetics, bubble-particle attachment and entrainment need parameters that are not measured on-line and change
with the ore, while the plant history already contains the relationships.
"""
    )
with intro_r:
    with st.container(border=True):
        st.markdown("**What this tool does**")
        st.markdown(
            "- Live prediction from unit-labelled sliders\n"
            "- Start from the plant median or any unseen historical hour\n"
            "- What-if curve around *your* operating point\n"
            "- Interactive parity, residual, importance and sensitivity plots\n"
            "- 25-model benchmark and Stage 1 hypothesis check\n"
            "- Data-quality screening and decay of the lab assay's value"
        )
st.markdown(
    """<div class="flow">
<div class="node"><b>Ground ore pulp</b><span>Hematite + quartz + water<br>% Fe, % SiO2 in feed<br>pulp flow, density</span></div>
<div class="arrow">➜</div>
<div class="node cond"><b>Conditioning</b><span>pH modifier (pH 9-11)<br>Starch (depressant)<br>Amine (collector)</span></div>
<div class="arrow">➜</div>
<div class="node"><b>7 flotation columns</b><span>Air flow per column<br>Froth level per column</span></div>
<div class="arrow">➜</div>
<div class="fork"><div class="node tail"><b>Froth overflow = tailings</b><span>Quartz carried up by bubbles</span></div>
<div class="node conc"><b>Underflow = iron concentrate</b><span>% SiO2 by lab assay (hourly, delayed)<br><i>= model target</i></span></div></div>
</div>
<p class="section-note">System boundary: the soft sensor uses the online variables from the ground pulp to the columns (and optionally the previous lab result) to predict the concentrate assay.</p>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# 2-3. Inputs and live prediction
# --------------------------------------------------------------------------
st.subheader("2 · Interactive inputs and live prediction")
st.caption("Sliders are limited to the range seen in the plant (0.5th-99.5th percentile): tree models cannot extrapolate, "
           "so values outside it would not be trustworthy.")

for col in fc.RAW_FEATURES:
    st.session_state.setdefault(f"in_{col}", float(np.clip(B["median"][col], S["lo"][col], S["hi"][col])))
st.session_state.setdefault("in_lab", float(np.clip(B["median"][fc.LAB1], S["lab_lo"], S["lab_hi"])))
st.session_state.setdefault("hist_measured", None)


def apply_preset():
    if (st.session_state.get("preset") or PRE_MED) == PRE_MED:
        row = B["median"]
        st.session_state["hist_measured"] = None
    else:
        ts = pd.Timestamp(st.session_state["hist_hour"])
        row = B["Xte"].loc[ts]
        st.session_state["hist_measured"] = float(B["yte"].loc[ts])
    for col in fc.RAW_FEATURES:
        st.session_state[f"in_{col}"] = float(np.clip(row[col], S["lo"][col], S["hi"][col]))
    st.session_state["in_lab"] = float(np.clip(row[fc.LAB1], S["lab_lo"], S["lab_hi"]))


def slider(col, container):
    lo, hi = float(S["lo"][col]), float(S["hi"][col])
    return container.slider(label_of(col), min_value=lo, max_value=hi, step=step_for(lo, hi), key=f"in_{col}")


left, right = st.columns([3, 2], gap="large")
with left:
    with st.container(border=True):
        c_a, c_b = st.columns([3, 2])
        choice = c_a.segmented_control("Model", [OPT_A, OPT_B], default=OPT_A, key="model_choice")
        tag = "B" if choice == OPT_B else "A"
        preset = c_b.segmented_control("Starting point", [PRE_MED, PRE_HIST], default=PRE_MED, key="preset",
                                       on_change=apply_preset)
        hours = [t.strftime("%Y-%m-%d %H:%M") for t in B["Xte"].index]
        st.selectbox("Historical hour from the test period (never used for training)", hours, key="hist_hour",
                     on_change=apply_preset, disabled=(preset or PRE_MED) != PRE_HIST)

        vals = {}
        t_feed, t_pulp, t_air, t_lvl, t_lab = st.tabs(
            [":material/science: Feed & reagents", ":material/water_drop: Pulp", ":material/air: Air flow (7 columns)",
             ":material/height: Froth level (7 columns)", ":material/biotech: Last lab assay"])
        with t_feed:
            f1, f2 = st.columns(2)
            for i, col in enumerate(["% Iron Feed", "% Silica Feed", "Starch Flow", "Amina Flow"]):
                vals[col] = slider(col, f1 if i % 2 == 0 else f2)
        with t_pulp:
            p1, p2 = st.columns(2)
            for i, col in enumerate(["Ore Pulp Flow", "Ore Pulp pH", "Ore Pulp Density"]):
                vals[col] = slider(col, p1 if i % 2 == 0 else p2)
        with t_air:
            a1, a2 = st.columns(2)
            for i, col in enumerate(fc.AIR_COLS):
                vals[col] = slider(col, a1 if i % 2 == 0 else a2)
        with t_lvl:
            l1, l2 = st.columns(2)
            for i, col in enumerate(fc.LEVEL_COLS):
                vals[col] = slider(col, l1 if i % 2 == 0 else l2)
        lab = None
        with t_lab:
            if tag == "B":
                lab = st.slider("SiO2 in concentrate one hour ago, from the lab [% SiO2]",
                                min_value=S["lab_lo"], max_value=S["lab_hi"], step=0.01, key="in_lab")
            else:
                st.info("Model A does not use the lab assay. Switch to Model B to enter it.")

mm = S["m"][tag]
raw_in = pd.DataFrame([vals])[fc.RAW_FEATURES]
X_user = fc.featurize(raw_in, lab=lab)
pred_user = float(mm["model"].predict(X_user)[0])
rmse_te, mae_te = mm["metrics"]["RMSE"], mm["metrics"]["MAE"]

with right:
    with st.container(border=True):
        st.markdown("**3 · Live model prediction**")
        limit = st.number_input("Quality limit [% SiO2] (illustrative, set your own)", min_value=0.5, max_value=6.0,
                                value=2.0, step=0.1)
        st.plotly_chart(ch.gauge(pred_user, limit, rmse_te))
        if pred_user - limit > rmse_te:
            st.error(f"Above the {limit:.1f} % limit by more than the typical error ({rmse_te:.2f}): likely off-spec.")
        elif limit - pred_user > rmse_te:
            st.success(f"Below the {limit:.1f} % limit by more than the typical error ({rmse_te:.2f}): likely in spec.")
        else:
            st.warning(f"Within one typical error ({rmse_te:.2f}) of the {limit:.1f} % limit: the model cannot say "
                       "reliably on which side the product lies.")
        pct = float((mm["ytr"] < pred_user).mean() * 100)
        st.caption(f"{mm['label']} · typical error on unseen hours ±{rmse_te:.2f} pts (MAE {mae_te:.2f}). "
                   f"The prediction is higher than {pct:.0f} % of the historical training hours.")
        if st.session_state.get("hist_measured") is not None and (preset or PRE_MED) == PRE_HIST:
            st.write(f"Lab-measured value at the selected historical hour: **{st.session_state['hist_measured']:.2f} %**")
        out = raw_in.assign(**{"Model": f"Model {tag}", "Predicted % SiO2": round(pred_user, 3)})
        st.download_button("Download this prediction (CSV)", out.to_csv(index=False).encode(),
                           file_name="silica_prediction.csv", mime="text/csv")
    if tag == "A" and mm["metrics"]["R2"] < 0.2:
        st.info("Model A has little skill on this plant (see *Model performance* below). Treat its output as a weak "
                "indication around the average, not as a measurement.")

wl, wr = st.columns([3, 2], gap="large")
with wl:
    with st.container(border=True):
        st.plotly_chart(ch.distribution(mm["ytr"], pred_user, rmse_te))


@st.fragment
def whatif(tag_, X_user_, pred_, rmse_):
    mdl = S["m"][tag_]
    st.markdown("**What-if: sensitivity around your operating point**")
    feat = st.selectbox("Vary one variable (all others stay at your slider values)", list(ch.SWEEP_LABELS.keys()),
                        format_func=lambda f: ch.SWEEP_LABELS[f], key="whatif_feat")
    grid = fc.feature_range(mdl["Xtr"], feat, 2, 98, 25)
    yv = fc.sweep(mdl["model"], X_user_, feat, grid)
    if feat == "AVG_AIR":
        cx = float(X_user_[fc.AIR_COLS].mean(axis=1).iloc[0])
    elif feat == "AVG_LEVEL":
        cx = float(X_user_[fc.LEVEL_COLS].mean(axis=1).iloc[0])
    else:
        cx = float(X_user_[feat].iloc[0])
    st.plotly_chart(ch.one_sweep(feat, grid, yv, cx, pred_, rmse_))
    st.caption(f"Over the 2nd-98th percentile range this variable moves the prediction by {np.ptp(yv):.2f} pts of SiO2 "
               f"(typical model error {rmse_:.2f}). It is an association in closed-loop plant data, not a controlled experiment.")


with wr:
    with st.container(border=True):
        whatif(tag, X_user, pred_user, rmse_te)

# --------------------------------------------------------------------------
# 4. Engineering analysis
# --------------------------------------------------------------------------
st.subheader("4 · Engineering analysis and interpretation")
tabs = st.tabs([":material/query_stats: Model performance", ":material/bar_chart: What drives the silica?",
                ":material/trending_up: Sensitivity & hypotheses", ":material/leaderboard: 25-model comparison",
                ":material/fact_check: Lab assay & data quality"])

# ---- tab 1 -----------------------------------------------------------------
with tabs[0]:
    tv = (st.segmented_control("Diagnostics for", ["Model A", "Model B"], default="Model A", key="perf_tag") or "Model A")[-1]
    d = S["m"][tv]
    yte, pte, m = d["yte"], d["pred"], d["metrics"]
    st.caption(f"Test set = the last 20 % of hours ({d['Xte'].index.min():%d %b} - {d['Xte'].index.max():%d %b} 2017), never used "
               "for fitting or tuning. The split is chronological because a soft sensor is always used on *future* hours.")
    mc = st.columns(3)
    mc[0].metric("R²", f"{m['R2']:.2f}")
    mc[1].metric("RMSE", f"{m['RMSE']:.2f} pts SiO2")
    mc[2].metric("MAE", f"{m['MAE']:.2f} pts SiO2")
    st.dataframe(d["table"].round(3), hide_index=True)
    g1, g2 = st.columns(2)
    g1.plotly_chart(ch.parity(yte, pte, f"Model {tv}: parity plot (test)"))
    g2.plotly_chart(ch.timeseries(yte, pte, f"Model {tv}: test period"))
    st.plotly_chart(ch.residuals(yte, pte, f"Model {tv}: residual diagnostics (test)"))
    sd = float(yte.std())
    res = np.asarray(yte) - np.asarray(pte)
    top = np.asarray(yte) >= np.quantile(yte, 0.9)
    with st.container(border=True):
        st.markdown("**Interpretation**")
        st.markdown(
            f"* **R² = {m['R2']:.2f}**: the model explains about {max(m['R2'], 0) * 100:.0f} % of the hour-to-hour variance of the "
            "concentrate silica. The rest comes from effects that are not among the inputs.\n"
            f"* **RMSE = {m['RMSE']:.2f} and MAE = {m['MAE']:.2f} points of SiO2** against a natural spread of sd = {sd:.2f}. "
            f"An RMSE near the sd means the prediction is only slightly better than quoting the average ({m['RMSE'] / sd:.2f} of the sd here). "
            "Because an iron-concentrate silica specification is of the order of one or two points, an error of this size decides "
            "whether a prediction is useful for control.\n"
            f"* **Bias on bad hours**: in the 10 % of test hours with the highest measured silica the mean residual is "
            f"{res[top].mean():+.2f} points ({'under' if res[top].mean() > 0 else 'over'}-prediction). Ensemble models shrink towards the "
            "mean, so they smooth the sharp silica excursions that matter most to the operator.\n"
            "* **Why the skill is limited**: concentrate quality depends strongly on ore mineralogy and quartz liberation, particle size, "
            "bubble size, froth stability and water chemistry. None of these is measured on-line here, and the closed-loop plant keeps many "
            "inputs in narrow bands, so the measured inputs carry little independent information."
        )
        if tv == "B":
            st.markdown("* **Model B** gets most of its skill from the previous lab value because the circuit state (ore type, reagent "
                        "condition) persists from one hour to the next; the last tab shows how fast that value decays.")

# ---- tab 2 -----------------------------------------------------------------
with tabs[1]:
    ti = (st.segmented_control("Importance for", ["Model A", "Model B"], default="Model A", key="imp_tag") or "Model A")[-1]
    d = S["m"][ti]
    imp = d["imp"]
    st.plotly_chart(ch.importance(imp, f"Model {ti}: grouped permutation importance (test set)"))
    first, rest = imp.iloc[0], imp.iloc[1:]
    with st.container(border=True):
        st.markdown("**Interpretation**")
        st.markdown(
            "The importance of a group is the **rise in test RMSE when all variables of that group are shuffled together** (rows permuted "
            "jointly, so linked variables such as amine flow and amine-per-pulp are not counted twice).\n\n"
            f"* Most important: **{first['group']}** (+{first['rmse_increase']:.3f} pts of RMSE).\n"
            "* Next: " + ", ".join(f"{r.group} (+{r.rmse_increase:.3f})" for r in rest.head(3).itertuples()) + ".\n"
            "* A value near zero means the model does not rely on the group for unseen hours, not that the chemistry is irrelevant: "
            "in closed-loop data the controllers keep these variables nearly constant, so they cannot explain the remaining variation."
        )
        if ti == "B":
            st.markdown("* In Model B the last lab assay dominates: the best predictor of the next silica value is the previous one, which "
                        "reflects the slowly changing state of the ore and reagent system.")

# ---- tab 3 -----------------------------------------------------------------
with tabs[2]:
    st.caption("Partial dependence: one variable is varied, all others keep their observed values. All panels share one y-scale, so the "
               "size of the effects can be compared fairly.")
    st.plotly_chart(ch.sweeps(S["curves"]))
    th = (st.segmented_control("Stage 1 hypothesis check for", ["Model A", "Model B"], default="Model A", key="hyp_tag") or "Model A")[-1]
    hc = S["m"][th]["hc"][["variable", "expected", "P10", "P90", "delta_silica_pts", "verdict", "reasoning"]].copy()
    icon = {"consistent": "✅ consistent", "opposite to hypothesis": "⚠️ opposite to hypothesis",
            "negligible effect": "➖ negligible effect", "no fixed expectation": "❔ no fixed expectation"}
    hc["verdict"] = hc["verdict"].map(icon)
    st.dataframe(
        hc.rename(columns={"variable": "Variable", "expected": "Stage 1", "delta_silica_pts": "Effect P10→P90 (pts SiO2)",
                           "verdict": "Verdict", "reasoning": "Stage 1 reasoning"}),
        hide_index=True,
        column_config={"P10": st.column_config.NumberColumn(format="%.2f"), "P90": st.column_config.NumberColumn(format="%.2f"),
                       "Effect P10→P90 (pts SiO2)": st.column_config.NumberColumn(format="%+.2f")},
    )
    with st.container(border=True):
        st.markdown("**Interpretation**")
        st.markdown(
            "* The table compares moving each variable from its 10th to its 90th percentile with the direction predicted in Stage 1; "
            "a change below 0.05 points is labelled *negligible*.\n"
            "* **Amine (collector).** Chemistry says more amine floats more quartz and lowers concentrate silica. If the model shows the "
            "opposite sign, the reason is **closed-loop operation**: operators and controllers *raise* the amine dose when product silica "
            "is already high or the ore is harder, so high amine co-occurs with high silica. The model learns this association, not the "
            "open-loop chemical effect; the hypothesis is **confounded, not refuted**.\n"
            "* **Feed silica and iron** act through mass balance: more quartz entering leaves more to remove with the same bubble capacity.\n"
            "* **pH, starch, air and froth level** have chemical optima (amine ionisation and quartz surface charge, hematite depression by "
            "starch, bubble loading, froth drainage). Flat curves mean the plant runs in a narrow band around those optima.\n"
            "* **Use with care**: the curves describe plant data and are not a guaranteed result of changing a set point."
        )

# ---- tab 4 -----------------------------------------------------------------
with tabs[3]:
    tc = (st.segmented_control("Leaderboard for", ["Model A", "Model B"], default="Model A", key="cmp_tag") or "Model A")[-1]
    lb = read_asset(f"leaderboard_model_{tc}.csv")
    if lb is None:
        st.info("Leaderboard file not found. Put leaderboard_model_A.csv / leaderboard_model_B.csv in an 'assets' folder.")
    else:
        st.plotly_chart(ch.leaderboard(lb, f"Model {tc}: all models, sorted by cross-validated RMSE"))
        st.dataframe(lb.round(3), hide_index=True)
        mean_cv = float(lb.loc[lb["Model"].str.contains("Mean predictor"), "CV RMSE"].iloc[0])
        n_beat = int((lb["CV RMSE"] < mean_cv).sum())
        with st.container(border=True):
            st.markdown("**Interpretation**")
            st.markdown(
                f"* {n_beat} of {len(lb) - 1} models beat the zero-skill mean predictor in time-series cross-validation (CV RMSE {mean_cv:.3f}). "
                "All use the same chronological split and forward-chaining folds (24 h gap); the deployed model was chosen on cross-validation, "
                "never on the test score.\n"
                "* Linear, kernel, tree, boosting (XGBoost, LightGBM, CatBoost) and neural-network families end within a small band. When 25 very "
                "different algorithms give nearly the same error, the limit is the **information in the data**, not the algorithm.\n"
                "* Models far above the mean predictor (e.g. the neural network) extrapolate badly when later operating conditions drift away from "
                "the training months: the plant is not stationary."
            )

# ---- tab 5 -----------------------------------------------------------------
with tabs[4]:
    st.plotly_chart(ch.quality_timeline(S["hourly"]))
    st.markdown(f"**Label screening.** Of {Q['hours_in_span']:,} hours in the campaign, {Q['hours_missing_gap']} are missing (plant data gap), "
                f"{Q['interpolated_labels']} labels were interpolated and {Q['frozen_labels']} repeated the same value for 3 or more hours "
                f"(a stale lab record). Only the {Q['usable_labels']:,} genuine assays are used as targets.")
    dl = read_asset("delay_sensitivity.csv")
    if dl is not None:
        st.plotly_chart(ch.delay(dl))
        with st.container(border=True):
            st.markdown("**Interpretation.** The older the last lab assay, the less it helps: Model B falls from a useful R² at 1 h to almost no "
                        "skill at 6 h, and the naive 'repeat the last assay' rule becomes worse than quoting the average after about 3 h. The "
                        "assay is valuable only when fresh, while the plant needs an estimate *between* assays. That is the practical reason for "
                        "a soft sensor, and why Model A (no lab input) is the one that matters for continuous operation even though its skill "
                        "is currently low.")

st.divider()
st.caption("Abdul Rehman (2023-CH-258) · Solan Shah (2023-CH-274) | Limitations: single plant and campaign (Mar-Sep 2017); closed-loop data; "
           "unmeasured ore and bubble properties; predictions are associations, not guaranteed process responses. "
           "Data: 'Quality Prediction in a Mining Process' (Kaggle).")
