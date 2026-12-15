"""
flotation_core.py
=================
Shared back-end for the Stage 2 pipeline (stage2_pipeline.py) and the Stage 3
Streamlit app (app.py).  Keeping ONE implementation guarantees that the numbers
shown in the app are the same numbers produced by the Stage 2 script.

System : reverse cationic froth flotation of iron ore (7 flotation columns)
Target : % SiO2 (silica) in the final iron ore concentrate  (hourly lab assay)
Data   : "Quality Prediction in a Mining Process" (Oliveira, 2017, Kaggle)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Column definitions
# --------------------------------------------------------------------------
TARGET = "% Silica Concentrate"
LEAK_COL = "% Iron Concentrate"          # same lab assay as target -> never an input
AIR_COLS = [f"Flotation Column {i:02d} Air Flow" for i in range(1, 8)]
LEVEL_COLS = [f"Flotation Column {i:02d} Level" for i in range(1, 8)]
RAW_FEATURES = (
    ["% Iron Feed", "% Silica Feed", "Starch Flow", "Amina Flow",
     "Ore Pulp Flow", "Ore Pulp pH", "Ore Pulp Density"]
    + AIR_COLS + LEVEL_COLS
)                                         # the 21 process inputs of Stage 1
ENGINEERED = ["Total Air Flow", "Mean Froth Level", "Amine per Pulp",
              "Starch per Pulp", "Starch to Amine Ratio"]
LAB1 = "Lab Silica (t-1 h)"               # previous hour's lab assay (Model B)
FEATURES_A = RAW_FEATURES + ENGINEERED    # Model A: process variables only
FEATURES_B = FEATURES_A + [LAB1]          # Model B: + last lab assay

FROZEN_MIN_RUN = 3     # >=3 identical consecutive hourly assays = stale label
TEST_FRACTION = 0.20
RANDOM_STATE = 42

# Units used for display (as labelled by the data provider)
UNITS = {
    "% Iron Feed": "% Fe", "% Silica Feed": "% SiO2",
    "Starch Flow": "m3/h (dataset label)", "Amina Flow": "m3/h (dataset label)",
    "Ore Pulp Flow": "t/h", "Ore Pulp pH": "-", "Ore Pulp Density": "t/m3",
}
for _c in AIR_COLS:
    UNITS[_c] = "Nm3/h"
for _c in LEVEL_COLS:
    UNITS[_c] = "mm"

# Stage 1 hypotheses (expected effect on % silica in concentrate)
HYPOTHESES = {
    "% Iron Feed": ("-", "Richer feed gives a cleaner concentrate"),
    "% Silica Feed": ("+", "More silica entering raises product silica"),
    "Starch Flow": ("?", "Protects hematite, but excess can depress quartz"),
    "Amina Flow": ("-", "More collector floats more quartz"),
    "Ore Pulp Flow": ("+", "Higher throughput shortens residence time"),
    "Ore Pulp pH": ("?", "Controls quartz charge and amine ionisation (optimum)"),
    "Ore Pulp Density": ("?", "Solids content changes bubble-particle contact"),
    "AVG_AIR": ("?", "More air floats more quartz but also entrains iron"),
    "AVG_LEVEL": ("-", "Deeper froth drains entrained particles"),
}


# --------------------------------------------------------------------------
# 1. Loading and hourly aggregation
# --------------------------------------------------------------------------
def load_raw(path):
    """Read the raw CSV.  The file uses a decimal COMMA, so decimal=',' is essential;
    without it every numeric column is read as text."""
    df = pd.read_csv(path, decimal=",")
    df["date"] = pd.to_datetime(df["date"])
    missing = [c for c in RAW_FEATURES + [TARGET, LEAK_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}")
    return df


def hourly_table(raw):
    """Aggregate the 20-second sensor rows to one row per lab hour and flag
    hours whose target label is not a genuine, fresh laboratory assay."""
    g = raw.groupby("date")
    hourly = g[RAW_FEATURES].mean()
    hourly[TARGET] = g[TARGET].first()
    hourly[LEAK_COL] = g[LEAK_COL].first()
    hourly["n_rows"] = g.size()

    # (a) interpolated labels: a real hourly assay is constant inside the hour;
    #     if the label changes within the hour, it was filled in by interpolation.
    hourly["label_interpolated"] = (g[TARGET].nunique() > 1).to_numpy()

    # (b) frozen labels: >= FROZEN_MIN_RUN identical consecutive hourly values
    #     (pairs of equal values happen by chance at 2-decimal resolution,
    #      longer runs are stale / held values).
    y = hourly[TARGET]
    t = hourly.index.to_series()
    new_run = (y.diff() != 0) | (t.diff() != pd.Timedelta(hours=1))
    run_id = new_run.cumsum()
    run_len = y.groupby(run_id).transform("size")
    hourly["label_frozen"] = ((run_len >= FROZEN_MIN_RUN)
                              & ~hourly["label_interpolated"]).to_numpy()
    hourly["label_ok"] = ~(hourly["label_interpolated"] | hourly["label_frozen"])
    return hourly


def save_hourly(hourly, path):
    hourly.to_csv(path, index_label="date")


def load_hourly(path):
    h = pd.read_csv(path, parse_dates=["date"], index_col="date")
    for c in ("label_interpolated", "label_frozen", "label_ok"):
        h[c] = h[c].astype(bool)
    return h


def quality_summary(hourly):
    """Counts used in the report: gap, interpolated, frozen, usable hours."""
    idx = hourly.index
    full = pd.date_range(idx.min(), idx.max(), freq=pd.Timedelta(hours=1))
    return {
        "hours_recorded": int(len(hourly)),
        "hours_in_span": int(len(full)),
        "hours_missing_gap": int(len(full) - len(hourly)),
        "interpolated_labels": int(hourly["label_interpolated"].sum()),
        "frozen_labels": int(hourly["label_frozen"].sum()),
        "usable_labels": int(hourly["label_ok"].sum()),
    }


# --------------------------------------------------------------------------
# 2. Feature engineering and dataset construction
# --------------------------------------------------------------------------
def add_engineered(df):
    """Process-chemistry features from the 21 raw inputs (row-wise, no leakage)."""
    out = df[RAW_FEATURES].copy()
    out["Total Air Flow"] = out[AIR_COLS].sum(axis=1)
    out["Mean Froth Level"] = out[LEVEL_COLS].mean(axis=1)
    out["Amine per Pulp"] = out["Amina Flow"] / out["Ore Pulp Flow"]
    out["Starch per Pulp"] = out["Starch Flow"] / out["Ore Pulp Flow"]
    out["Starch to Amine Ratio"] = out["Starch Flow"] / out["Amina Flow"]
    return out


def featurize(raw_inputs, lab=None):
    """Raw process inputs (+ optional last lab assay) -> model feature matrix
    with exactly the column order used for training."""
    X = add_engineered(raw_inputs)
    if lab is not None:
        X[LAB1] = np.asarray(lab, dtype=float)
    return X


def build_dataset(hourly, lab_lags=(1,), screen_labels=True):
    """Return X (features incl. requested lab lags) and y for hours whose label
    is trustworthy AND whose lagged labels (if any) are trustworthy.
    Lags are taken on a complete hourly grid, so they are true t-L hours even
    across the data gap.  screen_labels=False keeps every hour that has a label
    (used only for the sensitivity check in the Stage 2 report)."""
    idx = pd.date_range(hourly.index.min(), hourly.index.max(),
                        freq=pd.Timedelta(hours=1))
    full = hourly.reindex(idx)
    ok = full["label_ok"].eq(True) if screen_labels else full[TARGET].notna()
    y_trusted = full[TARGET].where(ok)
    X = add_engineered(full)
    for L in lab_lags:
        X[f"Lab Silica (t-{L} h)"] = y_trusted.shift(L)
    data = X.copy()
    data[TARGET] = y_trusted
    data = data.dropna()
    return data.drop(columns=TARGET), data[TARGET]


def chronological_split(X, y, test_fraction=TEST_FRACTION):
    """Earlier hours -> train, latest hours -> test (no shuffling)."""
    k = int(len(X) * (1 - test_fraction))
    return X.iloc[:k], X.iloc[k:], y.iloc[:k], y.iloc[k:]


# --------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------
def make_estimator(name, params=None, n_jobs=-1):
    """Pipeline(StandardScaler -> model).  The scaler lives INSIDE the pipeline,
    so it is re-fitted on the training part of every CV fold (no leakage)."""
    params = dict(params or {})
    if name == "mean":
        est = DummyRegressor(strategy="mean")
    elif name == "mlr":
        est = LinearRegression()
    elif name == "rf":
        base = dict(n_estimators=200, random_state=RANDOM_STATE, n_jobs=n_jobs)
        base.update(params)
        est = RandomForestRegressor(**base)
    elif name == "gb":
        base = dict(random_state=RANDOM_STATE)
        base.update(params)
        est = GradientBoostingRegressor(**base)
    else:
        raise ValueError(name)
    return Pipeline([("scaler", StandardScaler()), ("model", est)])


def param_grid(name, quick=False):
    """Hyper-parameter grids.  Both grids tune the capacity / regularisation of the
    trees (depth, leaf size, learning rate ...), which matters most because the
    signal-to-noise ratio of this plant data is low (over-fitting is the main risk)."""
    if name == "rf":
        if quick:
            return {"model__max_depth": [6, None], "model__min_samples_leaf": [20],
                    "model__max_features": [0.4], "model__n_estimators": [100]}
        return {"model__max_depth": [6, None], "model__min_samples_leaf": [5, 20],
                "model__max_features": [0.4, 1.0], "model__n_estimators": [150]}
    if name == "gb":
        if quick:
            return {"model__n_estimators": [100], "model__learning_rate": [0.03, 0.1],
                    "model__max_depth": [2], "model__subsample": [0.7],
                    "model__min_samples_leaf": [10]}
        return {"model__n_estimators": [100, 250], "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3], "model__subsample": [0.7],
                "model__min_samples_leaf": [10]}
    raise ValueError(name)


def tune(name, X_train, y_train, quick=False, n_splits=5, gap=24):
    """Grid search with a forward-chaining (TimeSeriesSplit) CV.  A 24-hour gap
    between each training and validation block limits leakage from strongly
    autocorrelated neighbouring hours."""
    pipe = make_estimator(name, n_jobs=1)  # parallelism handled by GridSearchCV
    cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    gs = GridSearchCV(pipe, param_grid(name, quick), cv=cv,
                      scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    return gs, best


def cv_rmse(name, params, X_train, y_train, n_splits=5, gap=24):
    """Cross-validated RMSE of one configuration (used for the untuned baselines)."""
    pipe = make_estimator(name, params, n_jobs=1)
    cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []
    for tr, va in cv.split(X_train):
        m = make_estimator(name, params, n_jobs=1).fit(X_train.iloc[tr], y_train.iloc[tr])
        scores.append(rmse(y_train.iloc[va], m.predict(X_train.iloc[va])))
    return float(np.mean(scores))


# --------------------------------------------------------------------------
# 4. Metrics, importance and sensitivity
# --------------------------------------------------------------------------
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def metrics(y, p):
    return {"R2": float(r2_score(y, p)), "RMSE": rmse(y, p),
            "MAE": float(mean_absolute_error(y, p))}


FEATURE_GROUPS = {
    "Feed grade (Fe, SiO2)": ["% Iron Feed", "% Silica Feed"],
    "Reagents (starch, amine, ratios)": ["Starch Flow", "Amina Flow", "Amine per Pulp",
                                         "Starch per Pulp", "Starch to Amine Ratio"],
    "Pulp (flow, pH, density)": ["Ore Pulp Flow", "Ore Pulp pH", "Ore Pulp Density"],
    "Air flow (7 columns)": AIR_COLS + ["Total Air Flow"],
    "Froth level (7 columns)": LEVEL_COLS + ["Mean Froth Level"],
    "Last lab assay (t-1 h)": [LAB1],
}


def grouped_permutation_importance(model, X_test, y_test, n_repeats=20, seed=RANDOM_STATE):
    """Increase in test RMSE when a whole group of related features is shuffled
    jointly (rows permuted together, so within-group relations are preserved).
    Groups avoid the importance of one physical effect being split across
    correlated columns (e.g. Amina Flow and Amine per Pulp)."""
    rng = np.random.RandomState(seed)
    base = rmse(y_test, model.predict(X_test))
    rows = []
    for gname, cols in FEATURE_GROUPS.items():
        cols = [c for c in cols if c in X_test.columns]
        if not cols:
            continue
        inc = []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = X_test[cols].to_numpy()[perm]
            inc.append(rmse(y_test, model.predict(Xp)) - base)
        rows.append((gname, float(np.mean(inc)), float(np.std(inc))))
    out = pd.DataFrame(rows, columns=["group", "rmse_increase", "std"])
    return out.sort_values("rmse_increase", ascending=False).reset_index(drop=True)


def sweep(model, X_ref, feature, grid, lab_value=None):
    """Average prediction when ONE process variable is set to each value in
    `grid` while all other variables keep their observed values (partial
    dependence).  `feature` is a raw column or the pseudo-features AVG_AIR /
    AVG_LEVEL (shift all 7 columns so that their mean equals the grid value).
    If X_ref has a single row, this is a local sensitivity around that point."""
    raw = X_ref[RAW_FEATURES].copy()
    lab = X_ref[LAB1].to_numpy() if LAB1 in X_ref.columns else None
    if lab_value is not None:
        lab = np.full(len(raw), float(lab_value))
    out = []
    for v in grid:
        tmp = raw.copy()
        if feature == "AVG_AIR":
            tmp[AIR_COLS] = tmp[AIR_COLS].sub(tmp[AIR_COLS].mean(axis=1), axis=0) + v
        elif feature == "AVG_LEVEL":
            tmp[LEVEL_COLS] = tmp[LEVEL_COLS].sub(tmp[LEVEL_COLS].mean(axis=1), axis=0) + v
        else:
            tmp[feature] = v
        out.append(float(np.mean(model.predict(featurize(tmp, lab)))))
    return np.array(out)


def feature_range(X, feature, lo=5, hi=95, n=25):
    """Grid between the lo/hi percentile of a feature (stays inside observed range)."""
    if feature == "AVG_AIR":
        s = X[AIR_COLS].mean(axis=1)
    elif feature == "AVG_LEVEL":
        s = X[LEVEL_COLS].mean(axis=1)
    else:
        s = X[feature]
    return np.linspace(np.percentile(s, lo), np.percentile(s, hi), n)


def hypothesis_check(model, X_train, threshold=0.05):
    """Compare model-implied effect (P90 vs P10 of each variable, partial
    dependence on the TRAINING data) with the Stage 1 hypotheses."""
    rows = []
    for feat, (exp, why) in HYPOTHESES.items():
        grid = feature_range(X_train, feat, 10, 90, 2)
        pd_vals = sweep(model, X_train, feat, grid)
        delta = float(pd_vals[1] - pd_vals[0])
        if abs(delta) < threshold:
            verdict = "negligible effect"
        elif exp == "?":
            verdict = "no fixed expectation"
        elif (exp == "+" and delta > 0) or (exp == "-" and delta < 0):
            verdict = "consistent"
        else:
            verdict = "opposite to hypothesis"
        rows.append({"variable": feat, "expected": exp, "P10": grid[0], "P90": grid[1],
                     "delta_silica_pts": delta, "verdict": verdict, "reasoning": why})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 5. Configuration shipped with the app
# --------------------------------------------------------------------------
def load_model_config(path):
    default = {"A": {"name": "gb", "params": {"n_estimators": 100, "learning_rate": 0.03,
                                              "max_depth": 2, "subsample": 0.7,
                                              "min_samples_leaf": 10}},
               "B": {"name": "gb", "params": {"n_estimators": 100, "learning_rate": 0.03,
                                              "max_depth": 2, "subsample": 0.7,
                                              "min_samples_leaf": 10}}}
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


# --------------------------------------------------------------------------
# 6. Model zoo: 20 additional regressors for a benchmark comparison
# --------------------------------------------------------------------------
import time as _time
import warnings as _warnings

from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor, VotingRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (BayesianRidge, ElasticNet, HuberRegressor, Lasso, Ridge)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def zoo_estimators():
    """Return {name: (family, estimator)} for 20 extra models.  Every model is wrapped
    in Pipeline(StandardScaler -> model), uses fixed, deliberately REGULARISED
    settings (this data set has a low signal-to-noise ratio) and runs on one core.
    Models from optional libraries (xgboost, lightgbm, catboost) are skipped with a
    message if the library is not installed."""
    rs = RANDOM_STATE
    z = {
        "Ridge":               ("Linear", Ridge(alpha=100.0)),
        "Lasso":               ("Linear", Lasso(alpha=0.05)),
        "ElasticNet":          ("Linear", ElasticNet(alpha=0.05, l1_ratio=0.5)),
        "Bayesian Ridge":      ("Linear", BayesianRidge()),
        "Huber regression":    ("Linear", HuberRegressor(alpha=1.0, max_iter=500)),
        "PLS regression":      ("Linear", PLSRegression(n_components=5)),
        "SVR (RBF)":           ("Kernel", SVR(C=1.0, epsilon=0.2, gamma="scale")),
        "Kernel Ridge (RBF)":  ("Kernel", KernelRidge(alpha=10.0, kernel="rbf", gamma=0.01)),
        "k-Nearest Neighbours": ("Instance", KNeighborsRegressor(n_neighbors=30)),
        "Decision Tree":       ("Tree", DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=rs)),
        "Extra Trees":         ("Tree ensemble", ExtraTreesRegressor(n_estimators=200, min_samples_leaf=10,
                                                                     max_features=0.5, random_state=rs, n_jobs=1)),
        "Bagging (trees)":     ("Tree ensemble", BaggingRegressor(
            DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=rs),
            n_estimators=100, max_samples=0.7, random_state=rs, n_jobs=1)),
        "AdaBoost":            ("Boosting", AdaBoostRegressor(
            DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=rs),
            n_estimators=100, learning_rate=0.05, random_state=rs)),
        "GB (Huber loss)":     ("Boosting", GradientBoostingRegressor(
            loss="huber", n_estimators=150, learning_rate=0.03, max_depth=2, subsample=0.7,
            min_samples_leaf=10, random_state=rs)),
        "HistGradientBoosting": ("Boosting", HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=20,
            l2_regularization=1.0, random_state=rs)),
        "MLP neural network":  ("Neural net", MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1.0, early_stopping=True,
            max_iter=500, random_state=rs)),
        "Voting (ET+HGB+SVR)": ("Ensemble of models", VotingRegressor([
            ("et", ExtraTreesRegressor(n_estimators=100, min_samples_leaf=10, max_features=0.5,
                                       random_state=rs, n_jobs=1)),
            ("hgb", HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_depth=3,
                                                  min_samples_leaf=20, l2_regularization=1.0,
                                                  random_state=rs)),
            ("svr", SVR(C=1.0, epsilon=0.2))])),
    }
    try:
        from xgboost import XGBRegressor
        z["XGBoost"] = ("Boosting (library)", XGBRegressor(
            n_estimators=200, learning_rate=0.03, max_depth=3, subsample=0.7, colsample_bytree=0.7,
            min_child_weight=5, reg_lambda=5.0, random_state=rs, n_jobs=1, verbosity=0))
    except ImportError:
        print("   [skipped] XGBoost not installed (pip install xgboost)")
    try:
        from lightgbm import LGBMRegressor
        z["LightGBM"] = ("Boosting (library)", LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=20, subsample=0.7,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=rs, n_jobs=1, verbose=-1))
    except ImportError:
        print("   [skipped] LightGBM not installed (pip install lightgbm)")
    try:
        from catboost import CatBoostRegressor
        z["CatBoost"] = ("Boosting (library)", CatBoostRegressor(
            iterations=300, learning_rate=0.05, depth=4, l2_leaf_reg=5.0, random_seed=rs,
            verbose=0, thread_count=1, allow_writing_files=False))
    except ImportError:
        print("   [skipped] CatBoost not installed (pip install catboost)")
    return {k: (fam, Pipeline([("scaler", StandardScaler()), ("model", est)]))
            for k, (fam, est) in z.items()}


def evaluate_zoo(X_train, y_train, X_test, y_test, n_splits=5, gap=24):
    """CV RMSE (forward-chaining, same folds as the tuned models) and untouched-test
    metrics for every zoo model.  A model that fails is reported and skipped, so one
    problem never stops the whole pipeline."""
    cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    rows = []
    for name, (family, est) in zoo_estimators().items():
        t0 = _time.time()
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                scores = []
                for tr, va in cv.split(X_train):
                    m = clone(est).fit(X_train.iloc[tr], y_train.iloc[tr])
                    scores.append(rmse(y_train.iloc[va], np.ravel(m.predict(X_train.iloc[va]))))
                final = clone(est).fit(X_train, y_train)
                p = np.ravel(final.predict(X_test))
            m_ = metrics(y_test, p)
            rows.append({"Model": name, "Family": family, "CV RMSE": float(np.mean(scores)),
                         "Test R2": m_["R2"], "Test RMSE": m_["RMSE"], "Test MAE": m_["MAE"],
                         "Fit time (s)": _time.time() - t0})
        except Exception as exc:  # noqa: BLE001
            print(f"   [skipped] {name}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)
