"""
app.py - Stage 3: Streamlit dashboard for the silica soft sensor (iron ore reverse flotation).

Run locally:   streamlit run app.py
Files needed next to this script:
    flotation_core.py, flotation_plots.py, hourly_data.csv, model_config.json
Optional (for the model-comparison and lab-delay tabs):
    assets/leaderboard_model_A.csv, assets/leaderboard_model_B.csv, assets/delay_sensitivity.csv
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import flotation_core as fc
import flotation_plots as fp

HERE = os.path.dirname(os.path.abspath(__file__))
HOURLY = os.path.join(HERE, "hourly_data.csv")
CONFIG = os.path.join(HERE, "model_config.json")
ASSETS = os.path.join(HERE, "assets")

MODEL_LABEL = {"gb": "Gradient Boosting", "rf": "Random Forest"}
SWEEP_FEATS = ["Amina Flow", "Starch Flow", "Ore Pulp pH", "Ore Pulp Flow", "Ore Pulp Density",
               "% Silica Feed", "% Iron Feed", "AVG_LEVEL", "AVG_AIR"]

st.set_page_config(page_title="Silica Soft Sensor - Iron Ore Flotation", page_icon="⚗️", layout="wide")


# --------------------------------------------------------------------------
# Backend: train the saved model configuration once and cache everything
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the models on the plant data (about 20-40 s the first time)...")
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
            rows.append({"Model": nm, "Test R2": m["R2"], "Test RMSE (pts SiO2)": m["RMSE"],
                         "Test MAE (pts SiO2)": m["MAE"]})
        samp = Xtr.sample(min(300, len(Xtr)), random_state=0)
        S["m"][tag] = {
            "X": X, "y": y, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "model": model,
            "pred": pred, "label": label, "table": pd.DataFrame(rows),
            "metrics": fc.metrics(yte, pred), "samp": samp,
            "imp": fc.grouped_permutation_importance(model, Xte, yte, n_repeats=15),
            "hc": fc.hypothesis_check(model, samp),
            "median": Xtr.median(),
        }
    # partial-dependence curves of both models on a common grid
    curves = []
    for ft in SWEEP_FEATS:
        g = fc.feature_range(S["m"]["A"]["samp"], ft, n=15)
        series = {}
        for tag in ("A", "B"):
            mm = S["m"][tag]
            series[f"Model {tag}"] = fc.sweep(mm["model"], mm["samp"], ft, g)
        curves.append({"feature": ft, "grid": g, "series": series})
    S["curves"] = curves
    # slider bounds: observed plant range (0.5th - 99.5th percentile)
    Xall = data["A"][0]
    S["lo"] = Xall[fc.RAW_FEATURES].quantile(0.005)
    S["hi"] = Xall[fc.RAW_FEATURES].quantile(0.995)
    yall = data["B"][1]
    S["lab_lo"], S["lab_hi"] = float(yall.quantile(0.005)), float(yall.quantile(0.995))
    return S


def read_asset(name):
    p = os.path.join(ASSETS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def label_of(col):
    u = fc.UNITS.get(col)
    return f"{col} [{u}]" if u else col


def step_for(lo, hi):
    return float(10 ** np.floor(np.log10(max(hi - lo, 1e-9) / 100.0)))


S = load_everything()
A, B = S["m"]["A"], S["m"]["B"]

# --------------------------------------------------------------------------
# 1. Introduction
# --------------------------------------------------------------------------
st.title("⚗️ Silica Soft Sensor for an Iron Ore Froth Flotation Plant")
st.caption("Stage 3 - End-to-end ML application | Chemical Engineering ML project | "
           "Abdul Rehman (2023-CH-258), Solan Shah (2023-CH-274)")

st.header("1. Introduction and system boundary")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        """
**The process.** Iron ore is upgraded by *reverse cationic flotation*. The ground ore pulp (hematite, Fe2O3, and
quartz, SiO2, in water) is conditioned with a **pH modifier** (pH about 9-11), **starch** (depressant that keeps
hematite hydrophilic) and **amine** (collector that makes quartz hydrophobic). In the flotation columns the air bubbles
carry **quartz up into the froth (tailings)**, while the iron-rich **concentrate leaves in the underflow**.

**The problem.** The quality indicator, % SiO2 in the concentrate, is measured by a laboratory assay about once per hour
and the result arrives late. Operators cannot react to a quality drift they have not yet seen.

**The ML task.** A *soft sensor*: a regression model that estimates the concentrate % SiO2 every hour from online
measurements (feed grade, reagent flows, pulp pH/flow/density, air flow and froth level of the 7 columns). Machine
learning is used because the first-principles flotation model (kinetics, bubble-particle attachment, entrainment) needs
parameters that are not measured on-line and change with the ore; the plant data already contain the relationships.

**Two models are offered**
* **Model A - process sensors only** (26 inputs, fully on-line, no lab needed).
* **Model B - process sensors + the last lab assay** (27 inputs; uses the previous hour's silica result).
"""
    )
with c2:
    st.markdown("**Key capabilities**")
    st.markdown(
        """
* Live prediction of % SiO2 in the concentrate from unit-labelled sliders
* Start from the plant median or from any historical hour of the test period
* What-if sensitivity curve around *your* operating point
* Honest diagnostics: parity, residuals, time series, importance
* Comparison of 25 ML models and of the Stage 1 hypotheses
* Data-quality screening and the decay of the value of the lab assay
"""
    )
    q = S["quality"]
    st.info(f"Data: {q['hours_recorded']:,} hourly records (Mar-Sep 2017) built from 737,453 raw 20-s rows. "
            f"{q['interpolated_labels']} interpolated and {q['frozen_labels']} frozen (stale) lab labels were removed; "
            f"{q['hours_missing_gap']} hours form a plant data gap.")
show(fp.fig_process_diagram())

# --------------------------------------------------------------------------
# 2-3. Inputs and live prediction
# --------------------------------------------------------------------------
st.header("2. Interactive inputs and live prediction")
st.caption("Sliders are limited to the range seen in the plant data (0.5th - 99.5th percentile): tree models cannot "
           "extrapolate beyond what they have seen, so predictions outside this range would not be trustworthy.")

# default values (once per session)
for col in fc.RAW_FEATURES:
    k = f"in_{col}"
    if k not in st.session_state:
        st.session_state[k] = float(np.clip(B["median"][col], S["lo"][col], S["hi"][col]))
if "in_lab" not in st.session_state:
    st.session_state["in_lab"] = float(np.clip(B["median"][fc.LAB1], S["lab_lo"], S["lab_hi"]))
st.session_state.setdefault("hist_measured", None)


def apply_preset():
    if st.session_state.get("preset") == "Plant median (typical hour)":
        row = B["median"]
        st.session_state["hist_measured"] = None
    else:
        ts = pd.Timestamp(st.session_state["hist_hour"])
        row = B["Xte"].loc[ts]
        st.session_state["hist_measured"] = float(B["yte"].loc[ts])
    for col in fc.RAW_FEATURES:
        st.session_state[f"in_{col}"] = float(np.clip(row[col], S["lo"][col], S["hi"][col]))
    st.session_state["in_lab"] = float(np.clip(row[fc.LAB1], S["lab_lo"], S["lab_hi"]))


left, right = st.columns([3, 2])
with left:
    which = st.radio("Model", ["Model A - process sensors only", "Model B - process sensors + last lab assay"],
                     horizontal=True)
    tag = "A" if which.startswith("Model A") else "B"
    mm = S["m"][tag]

    p1, p2 = st.columns(2)
    with p1:
        st.radio("Starting point", ["Plant median (typical hour)", "Historical hour (test period)"],
                 key="preset", on_change=apply_preset, horizontal=False)
    with p2:
        hours = [t.strftime("%Y-%m-%d %H:%M") for t in B["Xte"].index]
        st.selectbox("Historical hour (never used for training)", hours, key="hist_hour", on_change=apply_preset,
                     disabled=st.session_state.get("preset", "Plant median (typical hour)").startswith("Plant"))

    def slider(col, container):
        lo, hi = float(S["lo"][col]), float(S["hi"][col])
        return container.slider(label_of(col), min_value=lo, max_value=hi, step=step_for(lo, hi), key=f"in_{col}")

    st.subheader("Feed and conditioning")
    g1, g2 = st.columns(2)
    vals = {}
    cols_scalar = ["% Iron Feed", "% Silica Feed", "Starch Flow", "Amina Flow",
                   "Ore Pulp Flow", "Ore Pulp pH", "Ore Pulp Density"]
    for i, col in enumerate(cols_scalar):
        vals[col] = slider(col, g1 if i % 2 == 0 else g2)
    with st.expander("Air flow per flotation column (Nm3/h)"):
        a1, a2 = st.columns(2)
        for i, col in enumerate(fc.AIR_COLS):
            vals[col] = slider(col, a1 if i % 2 == 0 else a2)
    with st.expander("Froth level per flotation column (mm)"):
        l1, l2 = st.columns(2)
        for i, col in enumerate(fc.LEVEL_COLS):
            vals[col] = slider(col, l1 if i % 2 == 0 else l2)
    lab = None
    if tag == "B":
        lab = st.slider("Last lab assay: % SiO2 in concentrate one hour ago [% SiO2]",
                        min_value=S["lab_lo"], max_value=S["lab_hi"], step=0.01, key="in_lab")

# prediction
raw_in = pd.DataFrame([vals])[fc.RAW_FEATURES]
X_user = fc.featurize(raw_in, lab=lab)
pred_user = float(mm["model"].predict(X_user)[0])
rmse_te = mm["metrics"]["RMSE"]

with right:
    st.subheader("3. Live model prediction")
    st.metric("Predicted % SiO2 in the concentrate", f"{pred_user:.2f} %",
              help=f"Typical error on unseen hours (test RMSE): +/- {rmse_te:.2f} points of SiO2")
    st.caption(f"{mm['label']} - typical error on unseen hours: about +/- {rmse_te:.2f} points of SiO2 "
               f"(MAE {mm['metrics']['MAE']:.2f}).")
    limit = st.number_input("Quality limit for SiO2 in concentrate [% SiO2] (illustrative, set your own)",
                            min_value=0.5, max_value=6.0, value=2.0, step=0.1)
    if pred_user - limit > rmse_te:
        st.error(f"Predicted {pred_user:.2f} % is above the {limit:.1f} % limit by more than the typical error: "
                 "likely off-specification.")
    elif limit - pred_user > rmse_te:
        st.success(f"Predicted {pred_user:.2f} % is below the {limit:.1f} % limit by more than the typical error: "
                   "likely within specification.")
    else:
        st.warning(f"Predicted {pred_user:.2f} % is within one typical error of the {limit:.1f} % limit: "
                   "the model cannot say reliably on which side the product lies.")
    if st.session_state.get("hist_measured") is not None and st.session_state.get("preset", "").startswith("Hist"):
        st.write(f"Lab-measured value at the selected historical hour: **{st.session_state['hist_measured']:.2f} %** "
                 "(moving the sliders moves the prediction away from that hour).")
    if tag == "A" and mm["metrics"]["R2"] < 0.2:
        st.caption("Reading: Model A has little skill on this plant (see tab 'Model performance'); treat its output as a "
                   "weak indication around the average, not a measurement.")

    st.markdown("**What-if: sensitivity around your operating point**")
    feat = st.selectbox("Vary one variable (all others stay at your slider values)", list(fp.SWEEP_LABELS.keys()),
                        format_func=lambda f: fp.SWEEP_LABELS[f])
    grid = fc.feature_range(mm["Xtr"], feat, 2, 98, 25)
    yv = fc.sweep(mm["model"], X_user, feat, grid)
    if feat == "AVG_AIR":
        cx = float(X_user[fc.AIR_COLS].mean(axis=1).iloc[0])
    elif feat == "AVG_LEVEL":
        cx = float(X_user[fc.LEVEL_COLS].mean(axis=1).iloc[0])
    else:
        cx = float(X_user[feat].iloc[0])
    show(fp.fig_one_sweep(feat, grid, yv, cx, pred_user, f"{mm['label']}: local sensitivity"))
    span = float(np.max(yv) - np.min(yv))
    st.caption(f"Across the observed 2nd-98th percentile range this variable moves the prediction by "
               f"{span:.2f} points of SiO2 (typical model error is {rmse_te:.2f}). Read this curve as an association in "
               "closed-loop plant data, not as a controlled experiment.")

# --------------------------------------------------------------------------
# 4. Engineering analysis
# --------------------------------------------------------------------------
st.header("4. Engineering analysis and interpretation")
tabs = st.tabs(["Model performance", "What drives the silica?", "Sensitivity trends and hypotheses",
                "Model comparison (25 models)", "Lab assay value and data quality"])

# ---- tab 1 -----------------------------------------------------------------
with tabs[0]:
    tag_v = st.radio("Show diagnostics for", ["Model A", "Model B"], horizontal=True, key="perf_tag")[-1]
    d = S["m"][tag_v]
    yte, pte = d["yte"], d["pred"]
    st.markdown(f"Test set = the **last 20 % of hours** ({d['Xte'].index.min():%d %b} to {d['Xte'].index.max():%d %b} 2017), "
                "never used for fitting or tuning. The split is chronological because a soft sensor is always used on "
                "*future* hours.")
    st.dataframe(d["table"].round(3))
    cA, cB = st.columns(2)
    with cA:
        show(fp.fig_parity(yte, pte, f"Model {tag_v}: parity plot (test)"))
    with cB:
        show(fp.fig_timeseries(yte, pte, f"Model {tag_v}: test period"))
    show(fp.fig_residuals(yte, pte, f"Model {tag_v}: residual diagnostics (test)"))

    sd = float(yte.std())
    res = np.asarray(yte) - np.asarray(pte)
    top = np.asarray(yte) >= np.quantile(yte, 0.9)
    m = d["metrics"]
    st.markdown("**Interpretation**")
    st.markdown(
        f"* **R2 = {m['R2']:.2f}**: the model explains about {max(m['R2'], 0) * 100:.0f} % of the hour-to-hour variance of the "
        f"concentrate silica. The remaining variance comes from effects that are not among the inputs.\n"
        f"* **RMSE = {m['RMSE']:.2f} and MAE = {m['MAE']:.2f} points of SiO2** against a natural spread of "
        f"sd = {sd:.2f}. An RMSE close to the sd means the prediction is only slightly better than quoting the average "
        f"({m['RMSE'] / sd:.2f} of the sd here). Because the silica specification of an iron concentrate is of the order "
        "of one or two points, errors of this size decide whether a prediction is useful for control.\n"
        f"* **Bias on bad hours**: in the 10 % of test hours with the highest measured silica the mean residual is "
        f"{res[top].mean():+.2f} points ({'under' if res[top].mean() > 0 else 'over'}-prediction). Ensemble models shrink towards "
        "the mean, so they smooth out the sharp silica excursions that matter most to the operator.\n"
        "* **Why the skill is limited**: the quality of a flotation concentrate depends strongly on ore mineralogy and quartz "
        "liberation, particle size distribution, bubble size and froth stability and water chemistry. None of these is "
        "measured on-line in this data set, and the plant runs in closed loop (controllers keep many inputs in narrow bands), "
        "so the measured inputs carry little independent information."
    )
    if tag_v == "B":
        st.markdown("* **Model B** gains most of its skill from the previous lab value because the circuit state (ore type, "
                    "reagent condition) persists from one hour to the next; see the last tab for how fast this value decays.")

# ---- tab 2 -----------------------------------------------------------------
with tabs[1]:
    tag_i = st.radio("Show importance for", ["Model A", "Model B"], horizontal=True, key="imp_tag")[-1]
    d = S["m"][tag_i]
    show(fp.fig_importance(d["imp"], f"Model {tag_i}: grouped permutation importance (test set)"))
    imp = d["imp"]
    first = imp.iloc[0]
    rest = imp.iloc[1:]
    st.markdown("**Interpretation**")
    st.markdown(
        "The importance of a group is the **rise in test RMSE when all variables of that group are shuffled together** "
        "(rows permuted jointly, so physically linked variables such as amine flow and amine-per-pulp are not counted "
        "twice).\n\n"
        f"* The most important group is **{first['group']}** (+{first['rmse_increase']:.3f} points of RMSE).\n"
        f"* The next groups are: " + ", ".join(f"{r.group} (+{r.rmse_increase:.3f})" for r in rest.head(3).itertuples())
        + ".\n"
        "* Importance values close to zero (or negative) mean that the model does not rely on the group for unseen hours - "
        "not that the variable is chemically irrelevant. Flotation chemistry is real, but in closed-loop data the "
        "controllers keep these variables almost constant, so they cannot explain the remaining variation."
    )
    if tag_i == "B":
        st.markdown("* In Model B the last lab assay dominates: the best predictor of the next silica value is the previous one, "
                    "which reflects the slowly changing state of the ore and reagent system.")

# ---- tab 3 -----------------------------------------------------------------
with tabs[2]:
    st.markdown("Model-implied effect of each variable (partial dependence: one variable is varied, all others keep their "
                "observed values), shown on a **common y-scale** so that the size of effects can be compared fairly.")
    show(fp.fig_sweeps(S["curves"], title="Model-implied sensitivity (common y-scale)"))
    tag_h = st.radio("Stage 1 hypothesis check for", ["Model A", "Model B"], horizontal=True, key="hyp_tag")[-1]
    hc = S["m"][tag_h]["hc"][["variable", "expected", "P10", "P90", "delta_silica_pts", "verdict", "reasoning"]]
    st.dataframe(hc.rename(columns={"delta_silica_pts": "effect P10->P90 (pts SiO2)", "expected": "Stage 1 expectation"}).round(3))
    st.markdown("**Interpretation**")
    st.markdown(
        "* The table compares the effect of moving each variable from its 10th to its 90th percentile with the direction "
        "predicted in Stage 1 from flotation chemistry. A difference below 0.05 points is labelled *negligible*.\n"
        "* **Amine (collector).** Chemistry says more amine floats more quartz and lowers concentrate silica. If the model "
        "shows the opposite sign, the reason is **closed-loop operation**: operators and controllers *raise* the amine dose "
        "when product silica is already high or the ore is harder, so high amine co-occurs with high silica. The model "
        "learns this association, not the open-loop chemical effect, so the hypothesis is **confounded, not refuted**.\n"
        "* **Feed silica and feed iron** act through mass balance: more quartz entering the circuit leaves more to be "
        "removed by the same bubble capacity.\n"
        "* **pH, starch, air flow and froth level** have their chemistry optima (amine ionisation and quartz surface charge, "
        "hematite depression by starch, bubble loading and froth drainage). Flat curves mean the plant operates in a narrow "
        "band around those optima.\n"
        "* **Use with care**: these curves describe plant data and must not be read as a guaranteed result of changing a "
        "set point."
    )

# ---- tab 4 -----------------------------------------------------------------
with tabs[3]:
    tag_c = st.radio("Leaderboard for", ["Model A", "Model B"], horizontal=True, key="cmp_tag")[-1]
    lb = read_asset(f"leaderboard_model_{tag_c}.csv")
    if lb is None:
        st.info("Leaderboard file not found. Put leaderboard_model_A.csv / leaderboard_model_B.csv in an 'assets' folder.")
    else:
        show(fp.fig_leaderboard(lb, f"Model {tag_c}: all models"))
        st.dataframe(lb.round(3))
        mean_cv = float(lb.loc[lb["Model"].str.contains("Mean predictor"), "CV RMSE"].iloc[0])
        n_beat = int((lb["CV RMSE"] < mean_cv).sum())
        st.markdown("**Interpretation**")
        st.markdown(
            f"* {n_beat} of {len(lb) - 1} models beat the zero-skill mean predictor in time-series cross-validation (CV RMSE "
            f"{mean_cv:.3f}). Models were compared with the same chronological split and the same forward-chaining folds "
            "(24 h gap), and the deployed model was chosen on cross-validation, never on the test score.\n"
            "* The linear, kernel, tree, boosting (including XGBoost, LightGBM, CatBoost) and neural-network families all end "
            "within a small band. When 25 very different algorithms give nearly the same error, the limit is the "
            "**information contained in the data**, not the choice of algorithm.\n"
            "* Models that fall far above the mean predictor (e.g. the neural network) extrapolate badly when later operating "
            "conditions drift away from the training months: the plant is not stationary."
        )

# ---- tab 5 -----------------------------------------------------------------
with tabs[4]:
    show(fp.fig_quality_timeline(S["hourly"]))
    q = S["quality"]
    st.markdown(
        f"**Label screening.** Of {q['hours_in_span']:,} hours in the campaign, {q['hours_missing_gap']} are missing (plant data "
        f"gap), {q['interpolated_labels']} labels were interpolated and {q['frozen_labels']} repeated the same value for 3 or more "
        f"hours (a sign of a stale lab record). Only the {q['usable_labels']:,} genuine assays are used as targets."
    )
    dl = read_asset("delay_sensitivity.csv")
    if dl is not None:
        show(fp.fig_delay(dl[["lag_h", "R2"]], dl[["lag_h"]].assign(R2=dl["persistence_R2"])))
        st.dataframe(dl.rename(columns={"lag_h": "age of last assay (h)", "R2": "Model B R2", "persistence_R2": "persistence R2"}).round(3))
        st.markdown(
            "**Interpretation.** The older the last lab assay, the less it helps: Model B falls from a useful R2 at 1 h to "
            "almost no skill at 6 h, and the naive 'repeat the last assay' rule becomes worse than quoting the average after "
            "about 3 h. The assay is therefore valuable only when fresh, while the plant needs an estimate *between* assays. "
            "This is the practical reason for a soft sensor, and also why Model A (no lab input) is the one that matters for "
            "continuous operation even though its skill is currently low."
        )

st.divider()
st.caption("Limitations: single plant, single campaign (Mar-Sep 2017); closed-loop data; unmeasured ore and bubble "
           "properties; predictions are associations, not guaranteed process responses. Data: 'Quality Prediction in a "
           "Mining Process' (Kaggle).")
