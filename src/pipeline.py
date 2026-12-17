import os
import warnings
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    accuracy_score,
    f1_score,
    brier_score_loss,
    make_scorer
)
from sklearn.calibration import calibration_curve
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import (
    RandomSurvivalForest,
    GradientBoostingSurvivalAnalysis,
    ExtraSurvivalTrees,
    ComponentwiseGradientBoostingSurvivalAnalysis,
)
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
    brier_score,
)
from scipy.stats import wilcoxon
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

DAYS = [0, 90, 180, 270, 360, 540, 720, 900, 1080, 1260]
HORIZON_DAYS = 1095
THRESHOLD_RANGE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MODELS_NEEDING_ENCODING = ["coxph", "rsf", "gbsa", "xst", "c-gbsa"]
N_OUTER_SPLITS = 5
N_REPEATS = 3
N_INNER_SPLITS = 3


import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact


def table1_descriptive_statistics(
    df,
    continuous_cols,
    categorical_cols,
    event_col="EVENT",
    verbose=True,
):
    e_raw = df[event_col]
    if e_raw.dtype == object:
        E = (
            e_raw.astype(str).str.strip()
            .map({"True": 1, "False": 0})
        )
    else:
        E = e_raw.astype(int)

    group0 = df[E == 0]
    group1 = df[E == 1]

    n0 = len(group0)
    n1 = len(group1)

    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    rows = []

    # Overall header row
    rows.append({
        "feature"        : "N",
        "group"          : "overall",
        "censored"       : str(n0),
        "event"          : str(n1),
        "total"          : str(n0 + n1),
        "p_value"        : "",
        "test"           : "",
    })

    for col in continuous_cols:
        s0 = pd.to_numeric(group0[col], errors="coerce").dropna()
        s1 = pd.to_numeric(group1[col], errors="coerce").dropna()
        s_all = pd.to_numeric(df[col], errors="coerce").dropna()

        def iqr_str(s):
            if len(s) == 0:
                return "NA"
            med = s.median()
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            return str(round(med, 1)) + " [" + str(round(q1, 1)) + "-" + str(round(q3, 1)) + "]"

        stat_all = iqr_str(s_all)
        stat0 = iqr_str(s0)
        stat1 = iqr_str(s1)

        p_val = ""
        test_name = ""
        if len(s0) >= 3 and len(s1) >= 3:
            u_stat, p = mannwhitneyu(s0, s1, alternative="two-sided")
            p_val = str(round(float(p), 4))
            test_name = "Mann-Whitney U"

        rows.append({
            "feature"  : col,
            "group"    : "continuous",
            "total"    : stat_all,
            "censored" : stat0,
            "event"    : stat1,
            "p_value"  : p_val,
            "test"     : test_name,
        })
        
    for col in categorical_cols:
        c_all = df[col].dropna().astype(str)
        c0 = group0[col].dropna().astype(str)
        c1 = group1[col].dropna().astype(str)

        categories = sorted(c_all.unique().tolist())

        # Chi-square or Fisher exact depending on expected cell counts
        p_val = ""
        test_name = ""
        if len(categories) >= 2:
            ct = pd.crosstab(df[col].astype(str), E)
            if ct.shape[1] == 2:
                expected = ct.values.sum() * np.outer(
                    ct.sum(axis=1) / ct.values.sum(),
                    ct.sum(axis=0) / ct.values.sum()
                )
                if ct.shape[0] == 2 and (expected < 5).any():
                    try:
                        _, p = fisher_exact(ct.values)
                        p_val = str(round(float(p), 4))
                        test_name = "Fisher exact"
                    except Exception:
                        pass
                else:
                    try:
                        chi2, p, _, _ = chi2_contingency(ct)
                        p_val = str(round(float(p), 4))
                        test_name = "Chi-square"
                    except Exception:
                        pass

        # Feature header row (p-value shown here)
        rows.append({
            "feature"  : col,
            "group"    : "categorical",
            "total"    : "N=" + str(len(c_all)),
            "censored" : "N=" + str(len(c0)),
            "event"    : "N=" + str(len(c1)),
            "p_value"  : p_val,
            "test"     : test_name,
        })

        # One row per category
        for cat in categories:
            n_all_cat = int((c_all == cat).sum())
            n0_cat = int((c0 == cat).sum())
            n1_cat = int((c1 == cat).sum())

            pct_all = round(n_all_cat / len(c_all) * 100, 1) if len(c_all) > 0 else 0
            pct0 = round(n0_cat / len(c0) * 100, 1) if len(c0) > 0 else 0
            pct1 = round(n1_cat / len(c1) * 100, 1) if len(c1) > 0 else 0

            rows.append({
                "feature"  : "  " + str(cat),
                "group"    : "category_level",
                "total"    : str(n_all_cat) + " (" + str(pct_all) + "%)",
                "censored" : str(n0_cat) + " (" + str(pct0) + "%)",
                "event"    : str(n1_cat) + " (" + str(pct1) + "%)",
                "p_value"  : "",
                "test"     : "",
            })

    result = pd.DataFrame(rows)[[
        "feature", "total", "censored", "event", "p_value", "test"
    ]]

    col_labels = {
        "feature"  : "Feature",
        "total"    : "Total (N=" + str(n0 + n1) + ")",
        "censored" : "Ambulatory (N=" + str(n0) + ")",
        "event"    : "LoA (N=" + str(n1) + ")",
        "p_value"  : "p-value",
        "test"     : "Test",
    }
    result = result.rename(columns=col_labels)
    
    if verbose:
        print("=" * 60)
        print("TABLE 1 - Descriptive statistics by EVENT group")
        print("=" * 60)
        print("Censored (ambulatory at last follow-up) : " + str(n0))
        print("Event    (loss of ambulation)           : " + str(n1))
        print("Total                                   : " + str(n0 + n1))
        print("")
        print(result.to_string(index=False))

    return result

def create_stratification_label(df, age_col="CURRENT_AGE", event_col="EVENT"):
    age = pd.to_numeric(df[age_col], errors="coerce")
    bins = [0, 8, 11, 999]
    labels = ["young", "middle", "older"]
    age_group = pd.cut(age, bins=bins, labels=labels, right=False).astype(str)
    event = df[event_col].astype(str).str.strip()
    return age_group + "_" + event


def create_folds(df, age_col="CURRENT_AGE", event_col="EVENT",
                 n_splits=5, n_repeats=3, random_state=42):
    strat_label = create_stratification_label(df, age_col, event_col)
    le = LabelEncoder()
    strat_encoded = le.fit_transform(strat_label)
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    folds = list(rskf.split(df, strat_encoded))
    print("Folds created: " + str(len(folds)))
    print("Stratum distribution:")
    counts = strat_label.value_counts()
    for stratum, count in counts.items():
        print("  " + str(stratum) + " : " + str(count))
    return folds, strat_label


# def impute_fold(x_train, x_test, columns_to_impute, n_neighbors=5):
#     cols = [c for c in columns_to_impute if c in x_train.columns]
#     if not cols:
#         return x_train.copy(), x_test.copy()
#     imputer = KNNImputer(n_neighbors=n_neighbors)
#     x_train = x_train.copy()
#     x_test = x_test.copy()
#     train_cols = x_train.columns.tolist()
#     test_cols = x_test.columns.tolist()
#     x_train[cols] = imputer.fit_transform(x_train[cols])
#     x_test[cols] = imputer.transform(x_test[cols])
#     x_train = pd.DataFrame(x_train.values, columns=train_cols)
#     x_test = pd.DataFrame(x_test.values, columns=test_cols)
#     return x_train, x_test

def impute_fold(x_train, x_test, columns_to_impute):

    scaler = MinMaxScaler()
    imputer = KNNImputer(n_neighbors=5)

    x_train = x_train.copy()
    x_test = x_test.copy()

    # Scale only the columns to impute
    x_train[columns_to_impute] = scaler.fit_transform(
        x_train[columns_to_impute]
    )
    x_test[columns_to_impute] = scaler.transform(
        x_test[columns_to_impute]
    )

    # Impute
    x_train[columns_to_impute] = imputer.fit_transform(
        x_train[columns_to_impute]
    )
    x_test[columns_to_impute] = imputer.transform(
        x_test[columns_to_impute]
    )

    # Inverse transform to restore original scale
    x_train[columns_to_impute] = scaler.inverse_transform(
        x_train[columns_to_impute]
    )
    x_test[columns_to_impute] = scaler.inverse_transform(
        x_test[columns_to_impute]
    )

    return x_train, x_test


def encode_categoricals(x_train, x_test, categorical_cols):
    cat_cols = [c for c in categorical_cols if c in x_train.columns]
    if not cat_cols:
        return x_train.copy(), x_test.copy()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_train = x_train.copy()
    x_test = x_test.copy()
    train_cols = x_train.columns.tolist()
    test_cols = x_test.columns.tolist()
    x_train[cat_cols] = enc.fit_transform(x_train[cat_cols].astype(str))
    x_test[cat_cols] = enc.transform(x_test[cat_cols].astype(str))
    x_train = pd.DataFrame(x_train.values, columns=train_cols)
    x_test = pd.DataFrame(x_test.values, columns=test_cols)
    return x_train, x_test


def make_survival_array(event_series, time_series):
    events = np.where(
        event_series.astype(str).str.strip() == "True", True, False
    )
    times = time_series.astype(float).values
    return np.array(
        [(e, t) for e, t in zip(events, times)],
        dtype=[("Event", "bool"), ("Time", "f4")]
    )


def get_time_range(survival_funcs, y_time_test):
    all_times = np.concatenate([f.x for f in survival_funcs])
    t_min = max(float(y_time_test.min()), float(all_times.min()))
    t_max = min(float(y_time_test.max()), float(all_times.max()))
    return np.linspace(t_min, t_max, 100)

PARAM_GRIDS = {
    "coxph": {
        "coxnetsurvivalanalysis__l1_ratio": [0.1, 0.5, 0.9],
        "coxnetsurvivalanalysis__alpha_min_ratio": [0.01, 0.1, 0.5],
    },
    "rsf": {
        "n_estimators": [50, 100, 200],
        "max_features": ["sqrt", "log2", 0.5],
        "min_samples_leaf": [5, 10, 15],
    },
    "gbsa": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 4],
    },
    "xst": {
        "n_estimators": [50, 100, 200],
        "max_features": ["sqrt", "log2", 0.5],
        "min_samples_leaf": [5, 10, 15],
    },
    "c-gbsa": {
        "n_estimators": [50, 100, 200],
    },
    "catboost_clf": {
        "iterations": [100, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "depth": [4, 6, 8],
    },
    "catboost_reg": {
        "iterations": [100, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "depth": [4, 6, 8],
    },
}


def build_base_model(model_name):
    if model_name == "coxph":
        return make_pipeline(
            StandardScaler(with_mean=False),
            CoxnetSurvivalAnalysis(
                l1_ratio=0.9, alpha_min_ratio=0.01,
                fit_baseline_model=True, normalize=False,
            )
        )
    elif model_name == "rsf":
        return RandomSurvivalForest(random_state=42)
    elif model_name == "gbsa":
        return GradientBoostingSurvivalAnalysis(random_state=42)
    elif model_name == "xst":
        return ExtraSurvivalTrees(random_state=42)
    elif model_name == "c-gbsa":
        return ComponentwiseGradientBoostingSurvivalAnalysis()
    else:
        raise ValueError("Unknown model: " + str(model_name))

def cindex_scorer(estimator, X, y):
    try:
        risk = estimator.predict(X)
        event = y["Event"].astype(bool)
        time = y["Time"].astype(float)
        ci, _, _, _, _ = concordance_index_censored(event, time, risk)
        return float(ci)
    except Exception:
        return 0.0


def tune_model(model_name, x_train, surv_train, n_inner_splits=3):
    base = build_base_model(model_name)
    param_grid = PARAM_GRIDS.get(model_name, {})

    if not param_grid:
        base.fit(x_train, surv_train)
        return base, {}

    event_indicator = surv_train["Event"].astype(int)

    inner_cv = StratifiedKFold(
        n_splits=n_inner_splits, shuffle=True, random_state=42
    )
    cv_splits = list(inner_cv.split(x_train, event_indicator))

    gs = GridSearchCV(
        base,
        param_grid,
        cv=cv_splits,
        scoring=cindex_scorer,
        n_jobs=-1,
        refit=True,
        error_score=0.0,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(x_train, surv_train)

    return gs.best_estimator_, gs.best_params_

def fit_predict(model, x_train, x_test, surv_train):
    survival_funcs = model.predict_survival_function(x_test)
    hazard_funcs = model.predict_cumulative_hazard_function(x_test)
    risk_scores = model.predict(x_test)
    return survival_funcs, hazard_funcs, risk_scores

BASELINE_FEATURES = ["CURRENT_AGE", "nsaa_total", "steroid_type"]
BASELINE_AGE_THRESHOLDS = [8, 9, 10, 11, 12]


def run_baseline(x_train, x_test, y_train, y_test,
                 feature_cols=None, horizon_days=HORIZON_DAYS):
    if feature_cols is None:
        feature_cols = BASELINE_FEATURES

    avail = [c for c in feature_cols if c in x_train.columns]
    if not avail:
        print("WARNING: No baseline features found in data.")
        return None

    # Encode categoricals for baseline
    cat_in_baseline = [c for c in avail if x_train[c].dtype == object
                       or str(x_train[c].dtype) == "category"]
    x_tr = x_train[avail].copy()
    x_te = x_test[avail].copy()
    if cat_in_baseline:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_tr[cat_in_baseline] = enc.fit_transform(x_tr[cat_in_baseline].astype(str))
        x_te[cat_in_baseline] = enc.transform(x_te[cat_in_baseline].astype(str))

    # Fill remaining missing with median from train
    for col in avail:
        med = x_tr[col].median()
        x_tr[col] = x_tr[col].fillna(med)
        x_te[col] = x_te[col].fillna(med)

    event_train = np.where(
        y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    event_test = np.where(
        y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    time_test = y_test["TIME_IN_DAYS"].astype(float).values
    time_train = y_train["TIME_IN_DAYS"].astype(float).values

    # Task 1: logistic regression
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(x_tr, event_train)
    event_pred = clf.predict(x_te)
    event_prob = clf.predict_proba(x_te)[:, 1]

    # Task 2: linear regression
    reg = LinearRegression()
    reg.fit(x_tr, time_train)
    time_pred = np.clip(reg.predict(x_te), 0, horizon_days)

    # Age-only threshold rule (best threshold from train)
    if "CURRENT_AGE" in x_tr.columns:
        best_th, best_f1 = None, -1
        for th in BASELINE_AGE_THRESHOLDS:
            age_pred = (x_tr["CURRENT_AGE"] >= th).astype(int).values
            score = f1_score(event_train, age_pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = th
        age_pred_test = (x_te["CURRENT_AGE"] >= best_th).astype(int).values
        age_prob_test = x_te["CURRENT_AGE"].values / x_te["CURRENT_AGE"].max()
    else:
        age_pred_test = event_pred.copy()
        age_prob_test = event_prob.copy()
        best_th = None

    return {
        "event_true"    : event_test,
        "time_true"     : time_test,
        "event_pred_lr" : event_pred,
        "event_prob_lr" : event_prob,
        "time_pred_lr"  : time_pred,
        "event_pred_age": age_pred_test,
        "event_prob_age": age_prob_test,
        "age_threshold" : best_th,
        "features_used" : avail,
    }

def apply_threshold(survival_funcs, threshold):
    preds_event, preds_time = [], []
    for f in survival_funcs:
        survived = True
        for idx, val in enumerate(f(f.x)):
            if val < threshold:
                preds_event.append(1)
                preds_time.append(float(f.x[idx]))
                survived = False
                break
        if survived:
            preds_event.append(0)
            preds_time.append(float(f.x[-1]))
    return np.array(preds_event), np.array(preds_time)


def find_best_threshold(survival_funcs, y_train, threshold_range):
    event_train = np.where(
        y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
    )
    time_train = y_train["TIME_IN_DAYS"].astype(float).values
    mae_list, acc_list = [], []
    for threshold in threshold_range:
        ep, tp = apply_threshold(survival_funcs, threshold)
        sw = np.where((event_train == 0) & (ep == 0), 0, 1)
        mae_list.append(mean_absolute_error(time_train, tp, sample_weight=sw))
        acc_list.append(accuracy_score(event_train, ep))
    best_mae = threshold_range[mae_list.index(min(mae_list))]
    best_acc = threshold_range[acc_list.index(max(acc_list))]
    return (best_mae + best_acc) / 2


def get_survival_prob_at_horizon(survival_funcs, horizon=HORIZON_DAYS):
    probs = []
    for f in survival_funcs:
        if horizon <= f.x[-1]:
            probs.append(float(f(horizon)))
        else:
            probs.append(float(f(f.x[-1])))
    return np.array(probs)


def compute_brier_curve(surv_train, surv_test, surv_matrix, time_points):
    times_out, bs_out = [], []
    for t_idx, t in enumerate(time_points):
        try:
            _, bs = brier_score(surv_train, surv_test, surv_matrix[:, t_idx:t_idx+1], [t])
            times_out.append(t)
            bs_out.append(float(bs[0]))
        except Exception:
            pass
    return np.array(times_out), np.array(bs_out)


def compute_sensitivity_curve(event_true, time_true, event_pred, time_pred, days):
    scores = [0]
    for d in days[1:]:
        correct_true, correct_pred = 0, 0
        for te, tt, pe, pt in zip(event_true, time_true, event_pred, time_pred):
            if te != 0 and tt <= d:
                correct_true += 1
                if pe != 0 and pt <= d:
                    correct_pred += 1
        scores.append(correct_pred / correct_true if correct_true > 0 else 0)
    return np.array(scores)


def compute_f1_curve(event_true, time_true, event_pred, time_pred, days):
    scores = [0]
    for d in days[1:]:
        tp, fp, fn = 0, 0, 0
        for te, tt, pe, pt in zip(event_true, time_true, event_pred, time_pred):
            if te == 1 and tt <= d:
                if pe == 1 and pt <= d:
                    tp += 1
                else:
                    fn += 1
            elif te == 0 or tt > d:
                if pe == 1 and pt <= d:
                    fp += 1
        if tp == 0 or (tp + fp) == 0 or (tp + fn) == 0:
            scores.append(0)
        else:
            pr = tp / (tp + fp)
            re = tp / (tp + fn)
            scores.append((2 * pr * re) / (pr + re))
    return np.array(scores)

def bootstrap_curves(event_true, time_true, event_pred, time_pred,
                     days, n_bootstrap=1000, ci=0.95):
    n = len(event_true)
    rng = np.random.default_rng(42)
    boot_sens, boot_f1 = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_sens.append(compute_sensitivity_curve(
            event_true[idx], time_true[idx],
            event_pred[idx], time_pred[idx], days
        ))
        boot_f1.append(compute_f1_curve(
            event_true[idx], time_true[idx],
            event_pred[idx], time_pred[idx], days
        ))
    boot_sens = np.array(boot_sens)
    boot_f1 = np.array(boot_f1)
    alpha = (1 - ci) / 2
    return (
        np.quantile(boot_sens, alpha, axis=0),
        np.quantile(boot_sens, 1 - alpha, axis=0),
        np.quantile(boot_f1, alpha, axis=0),
        np.quantile(boot_f1, 1 - alpha, axis=0),
    )


def compute_fold_metrics(event_true, time_true, event_pred, time_pred,
                         risk_scores, surv_train, surv_test,
                         surv_matrix, time_points, event_prob=None):
    metrics = {}
    sw = np.where((event_true == 0) & (event_pred == 0), 0, 1)
    metrics["mae"] = round(float(mean_absolute_error(time_true, time_pred, sample_weight=sw)), 3)
    metrics["accuracy"] = round(float(accuracy_score(event_true, event_pred)), 3)
    metrics["f1"] = round(float(f1_score(event_true, event_pred, zero_division=0)), 3)
    rs = risk_scores if event_prob is None else event_prob
    try:
        ci_val, n_con, n_dis, _, _ = concordance_index_censored(
            event_true == 1, time_true, rs
        )
        metrics["c_index"] = round(float(ci_val), 3)
    except Exception:
        metrics["c_index"] = np.nan
    try:
        ci_ipcw, _, _, _, _ = concordance_index_ipcw(surv_train, surv_test, rs)
        metrics["c_index_ipcw"] = round(float(ci_ipcw), 3)
    except Exception:
        metrics["c_index_ipcw"] = np.nan
    try:
        ibs = integrated_brier_score(surv_train, surv_test, surv_matrix, time_points)
        metrics["ibs"] = round(float(ibs), 3)
    except Exception:
        metrics["ibs"] = np.nan
    return metrics


def bootstrap_metrics(event_true, time_true, event_pred, time_pred,
                      risk_scores, surv_train, surv_test,
                      surv_matrix, time_points, n_bootstrap=1000, ci=0.95):
    n = len(event_true)
    rng = np.random.default_rng(42)
    boot_ci, boot_ibs, boot_mae = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        et, tt = event_true[idx], time_true[idx]
        ep, tp = event_pred[idx], time_pred[idx]
        rs = risk_scores[idx]
        sc = surv_matrix[idx]
        st = surv_test[idx]
        try:
            v, _, _, _, _ = concordance_index_censored(et == 1, tt, rs)
            boot_ci.append(float(v))
        except Exception:
            pass
        try:
            boot_ibs.append(float(integrated_brier_score(surv_train, st, sc, time_points)))
        except Exception:
            pass
        try:
            sw = np.where((et == 0) & (ep == 0), 0, 1)
            boot_mae.append(float(mean_absolute_error(tt, tp, sample_weight=sw)))
        except Exception:
            pass
    alpha = (1 - ci) / 2
    def bounds(vals):
        if not vals:
            return np.nan, np.nan
        return round(float(np.quantile(vals, alpha)), 3), round(float(np.quantile(vals, 1 - alpha)), 3)
    lo_ci, hi_ci = bounds(boot_ci)
    lo_ibs, hi_ibs = bounds(boot_ibs)
    lo_mae, hi_mae = bounds(boot_mae)
    return {
        "c_index_lo": lo_ci, "c_index_hi": hi_ci,
        "ibs_lo": lo_ibs, "ibs_hi": hi_ibs,
        "mae_lo": lo_mae, "mae_hi": hi_mae,
    }

def run_survival_pipeline(
    df, target_columns, model_name, folds,
    categorical_cols=None, columns_to_impute=None,
    n_bootstrap=1000, threshold_range=None, save_shap=True,
):
    if threshold_range is None:
        threshold_range = THRESHOLD_RANGE
    if categorical_cols is None:
        categorical_cols = []

    x = df.drop(target_columns, axis=1)
    y = df[target_columns]
    os.makedirs("results/shap_values", exist_ok=True)
    os.makedirs("results/" + model_name, exist_ok=True)

    fold_metrics_list, fold_bootstrap_list = [], []
    fold_best_params = []
    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    y_event_prob = []
    risks = []
    surv_curves_all, time_range_all = [], []
    surv_train_all, surv_test_all = [], []
    brier_curves_all = []
    list_shap_values, list_test_sets = [], []
    baseline_results_all = []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("Fold " + str(i + 1) + "/" + str(len(folds)) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        baseline_res = run_baseline(x_train, x_test, y_train, y_test)
        baseline_results_all.append(baseline_res)

        if model_name in MODELS_NEEDING_ENCODING:
            x_train, x_test = encode_categoricals(x_train, x_test, categorical_cols)

        surv_train = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
        surv_test = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])

        print("  Tuning hyperparameters ...")
        model, best_params = tune_model(model_name, x_train, surv_train, N_INNER_SPLITS)
        fold_best_params.append({"fold": i + 1, **best_params})
        print("  Best params: " + str(best_params))

        surv_funcs_train, _, _ = fit_predict(model, x_train, x_train, surv_train)
        best_threshold = find_best_threshold(surv_funcs_train, y_train, threshold_range)
        print("  Best threshold: " + str(round(best_threshold, 3)))

        surv_funcs, hazard_funcs, risk_scores = fit_predict(model, x_train, x_test, surv_train)

        time_points = get_time_range(surv_funcs, y_test["TIME_IN_DAYS"].astype(float))
        surv_matrix = np.array([[f(t) for t in time_points] for f in surv_funcs])
        event_prob_horizon = get_survival_prob_at_horizon(surv_funcs, HORIZON_DAYS)
        risk_prob = 1 - event_prob_horizon

        event_pred, time_pred = apply_threshold(surv_funcs, best_threshold)
        event_true = np.where(
            y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_true = y_test["TIME_IN_DAYS"].astype(float).values
        event_true_train = np.where(
            y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_true_train = y_train["TIME_IN_DAYS"].astype(float).values

        brier_times, brier_vals = compute_brier_curve(
            surv_train, surv_test, surv_matrix, time_points
        )
        brier_curves_all.append({"times": brier_times, "scores": brier_vals})
        
        fold_m = compute_fold_metrics(
            event_true, time_true, event_pred, time_pred,
            risk_scores, surv_train, surv_test, surv_matrix, time_points
        )
        fold_m["fold"] = i + 1
        fold_m["threshold"] = round(best_threshold, 3)
        fold_metrics_list.append(fold_m)

        boot_m = bootstrap_metrics(
            event_true, time_true, event_pred, time_pred,
            risk_scores, surv_train, surv_test, surv_matrix, time_points,
            n_bootstrap=n_bootstrap
        )
        boot_m["fold"] = i + 1
        fold_bootstrap_list.append(boot_m)

        y_event_true.append(event_true)
        y_time_true.append(time_true)
        y_event_train.append(event_true_train)
        y_time_train.append(time_true_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        y_event_prob.append(risk_prob)
        risks.append(risk_scores)
        surv_curves_all.append(surv_matrix)
        time_range_all.append(time_points)
        surv_train_all.append(surv_train)
        surv_test_all.append(surv_test)

        if save_shap:
            try:
                data = shap.kmeans(x_train, min(20, len(x_train)))
                explainer = shap.KernelExplainer(
                    model.predict, data,
                    feature_names=x_train.columns.tolist()
                )
                shap_vals = explainer.shap_values(x_test)
                list_shap_values.append(shap_vals)
                list_test_sets.append(x_test)
                pd.DataFrame(shap_vals, columns=x_test.columns.tolist()).to_csv(
                    "results/shap_values/" + model_name + "_fold_" + str(i + 1) + "_feature_shap.csv"
                )
                pd.DataFrame(x_test).to_csv(
                    "results/shap_values/" + model_name + "_fold_" + str(i + 1) + "_x_test.csv"
                )
            except Exception as e:
                print("  SHAP failed fold " + str(i + 1) + ": " + str(e))

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    best_params_df = pd.DataFrame(fold_best_params)
    fold_metrics_df.to_csv("results/" + model_name + "/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv("results/" + model_name + "/fold_bootstrap_ci.csv", index=False)
    best_params_df.to_csv("results/" + model_name + "/best_hyperparams.csv", index=False)

    results = {
        "model_name"       : model_name,
        "fold_metrics"     : fold_metrics_df,
        "fold_bootstrap"   : fold_bootstrap_df,
        "best_params"      : best_params_df,
        "y_event_true"     : y_event_true,
        "y_time_true"      : y_time_true,
        "y_event_train"    : y_event_train,
        "y_time_train"     : y_time_train,
        "y_event_pred"     : y_event_pred,
        "y_time_pred"      : y_time_pred,
        "y_event_prob"     : y_event_prob,
        "risks"            : risks,
        "surv_curves"      : surv_curves_all,
        "time_ranges"      : time_range_all,
        "surv_train"       : surv_train_all,
        "surv_test"        : surv_test_all,
        "brier_curves"     : brier_curves_all,
        "shap_values"      : list_shap_values,
        "test_sets"        : list_test_sets,
        "baseline_results" : baseline_results_all,
    }
    return results

def run_catboost_pipeline(
    df, target_columns, folds,
    categorical_cols=None, columns_to_impute=None, n_bootstrap=1000,
):
    if categorical_cols is None:
        categorical_cols = []

    x = df.drop(target_columns, axis=1)
    y = df[target_columns]
    model_name = "catboost"
    os.makedirs("results/shap_values", exist_ok=True)
    os.makedirs("results/catboost", exist_ok=True)

    fold_metrics_list, fold_bootstrap_list = [], []
    fold_best_params = []
    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    y_event_prob = []
    list_shap_values, list_test_sets = [], []
    baseline_results_all = []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("CatBoost fold " + str(i + 1) + "/" + str(len(folds)) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        baseline_res = run_baseline(x_train, x_test, y_train, y_test)
        baseline_results_all.append(baseline_res)

        cat_cols = [c for c in categorical_cols if c in x_train.columns]
        for col in cat_cols:
            x_train[col] = x_train[col].astype(str)
            x_test[col] = x_test[col].astype(str)

        event_train = np.where(
            y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        event_test = np.where(
            y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_train = y_train["TIME_IN_DAYS"].astype(float).values
        time_test = y_test["TIME_IN_DAYS"].astype(float).values

        # Tune classifier with inner CV
        best_clf_params = {}
        best_reg_params = {}
        inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS)
        clf_param_grid = PARAM_GRIDS["catboost_clf"]
        best_auc, best_clf = -1, None
        from sklearn.metrics import roc_auc_score
        for its in clf_param_grid["iterations"]:
            for lr in clf_param_grid["learning_rate"]:
                for dep in clf_param_grid["depth"]:
                    fold_aucs = []
                    for tr_i, va_i in inner_cv.split(x_train, event_train):
                        clf_tmp = CatBoostClassifier(
                            iterations=its, learning_rate=lr, depth=dep,
                            cat_features=cat_cols, verbose=False
                        )
                        clf_tmp.fit(x_train.iloc[tr_i], event_train[tr_i])
                        prob_tmp = clf_tmp.predict_proba(x_train.iloc[va_i])[:, 1]
                        try:
                            fold_aucs.append(roc_auc_score(event_train[va_i], prob_tmp))
                        except Exception:
                            pass
                    if fold_aucs and np.mean(fold_aucs) > best_auc:
                        best_auc = np.mean(fold_aucs)
                        best_clf_params = {"iterations": its, "learning_rate": lr, "depth": dep}

        clf = CatBoostClassifier(cat_features=cat_cols, verbose=False, **best_clf_params)
        clf.fit(x_train, event_train)
        event_pred = clf.predict(x_test).astype(int)
        event_prob = clf.predict_proba(x_test)[:, 1]
        
        # Tune regressor with inner CV
        best_mae_reg, best_reg = float("inf"), None
        reg_param_grid = PARAM_GRIDS["catboost_reg"]
        inner_cv_reg = StratifiedKFold(n_splits=N_INNER_SPLITS)
        for its in reg_param_grid["iterations"]:
            for lr in reg_param_grid["learning_rate"]:
                for dep in reg_param_grid["depth"]:
                    fold_maes = []
                    for tr_i, va_i in inner_cv_reg.split(x_train, event_train):
                        reg_tmp = CatBoostRegressor(
                            iterations=its, learning_rate=lr, depth=dep,
                            cat_features=cat_cols, verbose=False
                        )
                        reg_tmp.fit(x_train.iloc[tr_i], time_train[tr_i])
                        pred_tmp = reg_tmp.predict(x_train.iloc[va_i])
                        sw = np.where((event_train[va_i] == 0) & (pred_tmp < 0), 0, 1)
                        fold_maes.append(mean_absolute_error(time_train[va_i], pred_tmp, sample_weight=sw))
                    if np.mean(fold_maes) < best_mae_reg:
                        best_mae_reg = np.mean(fold_maes)
                        best_reg_params = {"iterations": its, "learning_rate": lr, "depth": dep}

        reg = CatBoostRegressor(cat_features=cat_cols, verbose=False, **best_reg_params)
        reg.fit(x_train, time_train)
        time_pred = np.clip(reg.predict(x_test), 0, HORIZON_DAYS)

        fold_best_params.append({
            "fold": i + 1,
            "clf_params": str(best_clf_params),
            "reg_params": str(best_reg_params),
        })
        print("  Best clf params: " + str(best_clf_params))
        print("  Best reg params: " + str(best_reg_params))

        # Metrics - no survival arrays for CatBoost
        surv_train_dummy = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
        surv_test_dummy = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])
        dummy_matrix = np.zeros((len(event_test), 1))
        dummy_points = np.array([float(y_test["TIME_IN_DAYS"].median())])

        fold_m = compute_fold_metrics(
            event_test, time_test, event_pred, time_pred,
            event_prob, surv_train_dummy, surv_test_dummy,
            dummy_matrix, dummy_points, event_prob=event_prob
        )
        fold_m["fold"] = i + 1
        fold_m["ibs"] = np.nan
        fold_m["c_index_ipcw"] = np.nan
        fold_metrics_list.append(fold_m)

        boot_m = {
            "fold": i + 1,
            "c_index_lo": np.nan, "c_index_hi": np.nan,
            "ibs_lo": np.nan, "ibs_hi": np.nan,
            "mae_lo": np.nan, "mae_hi": np.nan,
        }
        rng = np.random.default_rng(42)
        boot_ci_vals, boot_mae_vals = [], []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(event_test), size=len(event_test))
            et, tt = event_test[idx], time_test[idx]
            ep, tp = event_pred[idx], time_pred[idx]
            prob_b = event_prob[idx]
            try:
                v, _, _, _, _ = concordance_index_censored(et == 1, tt, prob_b)
                boot_ci_vals.append(float(v))
            except Exception:
                pass
            try:
                sw = np.where((et == 0) & (ep == 0), 0, 1)
                boot_mae_vals.append(float(mean_absolute_error(tt, tp, sample_weight=sw)))
            except Exception:
                pass
        alpha = 0.025
        if boot_ci_vals:
            boot_m["c_index_lo"] = round(float(np.quantile(boot_ci_vals, alpha)), 3)
            boot_m["c_index_hi"] = round(float(np.quantile(boot_ci_vals, 1 - alpha)), 3)
        if boot_mae_vals:
            boot_m["mae_lo"] = round(float(np.quantile(boot_mae_vals, alpha)), 3)
            boot_m["mae_hi"] = round(float(np.quantile(boot_mae_vals, 1 - alpha)), 3)
        fold_bootstrap_list.append(boot_m)

        y_event_true.append(event_test)
        y_time_true.append(time_test)
        y_event_train.append(event_train)
        y_time_train.append(time_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        y_event_prob.append(event_prob)
        
        # SHAP with TreeExplainer for CatBoost
        try:
            pool_test = Pool(x_test, event_test, cat_features=cat_cols)
            explainer_clf = shap.TreeExplainer(clf)
            shap_clf = explainer_clf.shap_values(pool_test)
            list_shap_values.append(shap_clf)
            list_test_sets.append(x_test)
            pd.DataFrame(shap_clf, columns=x_test.columns.tolist()).to_csv(
                "results/shap_values/catboost_clf_fold_" + str(i + 1) + "_feature_shap.csv"
            )
            pd.DataFrame(x_test).to_csv(
                "results/shap_values/catboost_clf_fold_" + str(i + 1) + "_x_test.csv"
            )
        except Exception as e:
            print("  SHAP failed fold " + str(i + 1) + ": " + str(e))

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    best_params_df = pd.DataFrame(fold_best_params)
    fold_metrics_df.to_csv("results/catboost/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv("results/catboost/fold_bootstrap_ci.csv", index=False)
    best_params_df.to_csv("results/catboost/best_hyperparams.csv", index=False)

    return {
        "model_name"       : "catboost",
        "fold_metrics"     : fold_metrics_df,
        "fold_bootstrap"   : fold_bootstrap_df,
        "best_params"      : best_params_df,
        "y_event_true"     : y_event_true,
        "y_time_true"      : y_time_true,
        "y_event_train"    : y_event_train,
        "y_time_train"     : y_time_train,
        "y_event_pred"     : y_event_pred,
        "y_time_pred"      : y_time_pred,
        "y_event_prob"     : y_event_prob,
        "risks"            : y_event_prob,
        "surv_curves"      : [],
        "time_ranges"      : [],
        "surv_train"       : [],
        "surv_test"        : [],
        "brier_curves"     : [],
        "shap_values"      : list_shap_values,
        "test_sets"        : list_test_sets,
        "baseline_results" : baseline_results_all,
    }


def plot_brier_curves(all_model_results, save_dir="results"):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#1D9E75", "#378ADD", "#E24B4A", "#EF9F27", "#9B59B6", "#E67E22"]
    for idx, (name, res) in enumerate(all_model_results.items()):
        if not res["brier_curves"]:
            continue
        all_times, all_scores = [], []
        for bc in res["brier_curves"]:
            all_times.append(bc["times"])
            all_scores.append(bc["scores"])
        min_len = min(len(t) for t in all_times)
        times_common = all_times[0][:min_len]
        scores_arr = np.array([s[:min_len] for s in all_scores])
        mean_bs = scores_arr.mean(axis=0)
        std_bs = scores_arr.std(axis=0)
        color = colors[idx % len(colors)]
        ax.plot(times_common, mean_bs, label=name, color=color, linewidth=2)
        ax.fill_between(times_common, mean_bs - std_bs, mean_bs + std_bs,
                        alpha=0.15, color=color)
    ax.axhline(0.25, color="black", linestyle="--", linewidth=1, label="Uninformative (0.25)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Brier score")
    ax.set_title("Time-varying Brier score curves (mean +/- std across folds)")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_dir + "/brier_curves_comparison.png", dpi=150)
    plt.show()


def plot_calibration_curves(all_model_results, horizon_days=HORIZON_DAYS,
                            n_bins=10, save_dir="results"):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    colors = ["#1D9E75", "#378ADD", "#E24B4A", "#EF9F27", "#9B59B6", "#E67E22"]

    for idx, (name, res) in enumerate(all_model_results.items()):
        all_probs = np.concatenate(res["y_event_prob"])
        all_true = np.concatenate(res["y_event_true"])
        if len(all_probs) == 0:
            continue
        try:
            fraction_pos, mean_pred = calibration_curve(
                all_true, all_probs, n_bins=n_bins, strategy="quantile"
            )
            color = colors[idx % len(colors)]
            ax.plot(mean_pred, fraction_pos, marker="o", label=name,
                    color=color, linewidth=2, markersize=5)
        except Exception as e:
            print("Calibration failed for " + name + ": " + str(e))

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curves at t=" + str(horizon_days) + " days")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_dir + "/calibration_curves.png", dpi=150)
    plt.show()

def compute_cross_model_shap_agreement(
    model_names,
    n_folds,
    top_n=10,
    save_dir="results",
):
    # Build a mapping from model name to the actual file prefix used when saving
    # CatBoost saves as catboost_clf_fold_N, all others save as {name}_fold_N
    def get_shap_path(name, fold_i):
        if name == "catboost":
            return "results/shap_values/catboost_clf_fold_" + str(fold_i) + "_feature_shap.csv"
        return "results/shap_values/" + name + "_fold_" + str(fold_i) + "_feature_shap.csv"

    model_top_features = {}
    for name in model_names:
        all_top = set()
        for i in range(1, n_folds + 1):
            path = get_shap_path(name, i)
            if not os.path.exists(path):
                continue
            df_shap = pd.read_csv(path)
            if "Unnamed: 0" in df_shap.columns:
                df_shap = df_shap.drop(columns="Unnamed: 0")
            mean_abs = np.abs(df_shap.values).mean(axis=0)
            ranked = pd.Series(
                mean_abs, index=df_shap.columns
            ).sort_values(ascending=False)
            all_top.update(ranked.head(top_n).index.tolist())
        model_top_features[name] = all_top
        print(name + ": " + str(len(all_top)) + " unique features in top " + str(top_n) + " across folds")

    all_features = sorted(
        set(f for feats in model_top_features.values() for f in feats)
    )
    agreement = pd.DataFrame(index=all_features)
    for name, feats in model_top_features.items():
        agreement[name] = [1 if f in feats else 0 for f in all_features]
    agreement["n_models"] = agreement[list(model_top_features.keys())].sum(axis=1)
    agreement = agreement.sort_values("n_models", ascending=False)
    agreement.to_csv(save_dir + "/shap_cross_model_agreement.csv")

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(
        max(8, len(model_top_features) * 1.5),
        max(6, len(all_features) * 0.3)
    ))
    sns.heatmap(
        agreement[list(model_top_features.keys())].astype(float),
        annot=True, fmt=".0f", cmap="Greens",
        ax=ax, linewidths=0.3, vmin=0, vmax=1,
        cbar_kws={"label": "In top " + str(top_n)}
    )
    ax.set_title(
        "SHAP cross-model feature agreement (top " + str(top_n) + " per model)"
    )
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(save_dir + "/shap_cross_model_agreement.png", dpi=150)
    plt.show()
    return agreement


def compute_shap_consistency(model_name, n_folds, top_n=10):
    def get_shap_path(name, fold_i):
        if name == "catboost":
            return "results/shap_values/catboost_clf_fold_" + str(fold_i) + "_feature_shap.csv"
        return "results/shap_values/" + name + "_fold_" + str(fold_i) + "_feature_shap.csv"

    fold_top_features = []
    for i in range(1, n_folds + 1):
        path = get_shap_path(model_name, i)
        if not os.path.exists(path):
            continue
        df_shap = pd.read_csv(path)
        if "Unnamed: 0" in df_shap.columns:
            df_shap = df_shap.drop(columns="Unnamed: 0")
        mean_abs = np.abs(df_shap.values).mean(axis=0)
        ranked = pd.Series(
            mean_abs, index=df_shap.columns
        ).sort_values(ascending=False)
        fold_top_features.append(ranked.head(top_n).index.tolist())

    if not fold_top_features:
        print("No SHAP files found for " + model_name)
        return pd.DataFrame()

    all_features = sorted(
        set(f for fold in fold_top_features for f in fold)
    )
    consistency = pd.DataFrame(index=all_features)
    for i, fold_feats in enumerate(fold_top_features):
        consistency["fold_" + str(i + 1)] = [
            1 if f in fold_feats else 0 for f in all_features
        ]
    consistency["n_folds_present"] = consistency.sum(axis=1)
    consistency["pct_folds"] = round(
        consistency["n_folds_present"] / len(fold_top_features) * 100, 1
    )
    consistency = consistency.sort_values("n_folds_present", ascending=False)
    consistency.to_csv("results/" + model_name + "/shap_consistency.csv")
    return consistency

# def compute_shap_consistency(model_name, n_folds, top_n=10):
#     fold_top_features = []
#     for i in range(1, n_folds + 1):
#         path = "results/shap_values/" + model_name + "_fold_" + str(i) + "_feature_shap.csv"
#         if not os.path.exists(path):
#             continue
#         df_shap = pd.read_csv(path)
#         if "Unnamed: 0" in df_shap.columns:
#             df_shap = df_shap.drop(columns="Unnamed: 0")
#         mean_abs = np.abs(df_shap.values).mean(axis=0)
#         ranked = pd.Series(mean_abs, index=df_shap.columns).sort_values(ascending=False)
#         fold_top_features.append(ranked.head(top_n).index.tolist())

#     all_features = sorted(set(f for fold in fold_top_features for f in fold))
#     consistency = pd.DataFrame(index=all_features)
#     for i, fold_feats in enumerate(fold_top_features):
#         consistency["fold_" + str(i + 1)] = [1 if f in fold_feats else 0 for f in all_features]
#     consistency["n_folds_present"] = consistency.sum(axis=1)
#     consistency["pct_folds"] = round(consistency["n_folds_present"] / len(fold_top_features) * 100, 1)
#     consistency = consistency.sort_values("n_folds_present", ascending=False)
#     consistency.to_csv("results/" + model_name + "/shap_consistency.csv")
#     return consistency


# def compute_cross_model_shap_agreement(model_names, n_folds, top_n=10, save_dir="results"):
#     model_top_features = {}
#     for name in model_names:
#         all_top = set()
#         for i in range(1, n_folds + 1):
#             path = "results/shap_values/" + name + "_fold_" + str(i) + "_feature_shap.csv"
#             if not os.path.exists(path):
#                 continue
#             df_shap = pd.read_csv(path)
#             if "Unnamed: 0" in df_shap.columns:
#                 df_shap = df_shap.drop(columns="Unnamed: 0")
#             mean_abs = np.abs(df_shap.values).mean(axis=0)
#             ranked = pd.Series(mean_abs, index=df_shap.columns).sort_values(ascending=False)
#             all_top.update(ranked.head(top_n).index.tolist())
#         model_top_features[name] = all_top

#     all_features = sorted(set(f for feats in model_top_features.values() for f in feats))
#     agreement = pd.DataFrame(index=all_features)
#     for name, feats in model_top_features.items():
#         agreement[name] = [1 if f in feats else 0 for f in all_features]
#     agreement["n_models"] = agreement.sum(axis=1)
#     agreement = agreement.sort_values("n_models", ascending=False)
#     agreement.to_csv(save_dir + "/shap_cross_model_agreement.csv")

#     fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.5), max(6, len(all_features) * 0.3)))
#     import seaborn as sns
#     sns.heatmap(
#         agreement[model_names].astype(float),
#         annot=True, fmt=".0f", cmap="Greens",
#         ax=ax, linewidths=0.3, vmin=0, vmax=1,
#         cbar_kws={"label": "In top " + str(top_n)}
#     )
#     ax.set_title("SHAP cross-model feature agreement (top " + str(top_n) + " per model)")
#     ax.set_ylabel("Feature")
#     plt.tight_layout()
#     plt.savefig(save_dir + "/shap_cross_model_agreement.png", dpi=150)
#     plt.show()
#     return agreement

def compare_models(model_results, metric="c_index", alpha=0.05):
    model_names = list(model_results.keys())
    print("=" * 60)
    print("MODEL COMPARISON - " + metric)
    print("=" * 60)
    summary_rows = []
    for name, res in model_results.items():
        fold_df = res["fold_metrics"]
        vals = fold_df[metric].dropna().values if metric in fold_df.columns else np.array([])
        if len(vals) == 0:
            summary_rows.append({"model": name, "mean": np.nan, "std": np.nan,
                                  "median": np.nan, "min": np.nan, "max": np.nan, "n_folds": 0})
            continue
        summary_rows.append({
            "model"  : name,
            "mean"   : round(float(np.mean(vals)), 3),
            "std"    : round(float(np.std(vals)), 3),
            "median" : round(float(np.median(vals)), 3),
            "min"    : round(float(np.min(vals)), 3),
            "max"    : round(float(np.max(vals)), 3),
            "n_folds": len(vals),
        })
    summary_df = pd.DataFrame(summary_rows).sort_values("mean", ascending=False)
    print(summary_df.to_string(index=False))
    summary_df.to_csv("results/model_comparison_" + metric + ".csv", index=False)

    n_pairs = max(1, len(model_names) * (len(model_names) - 1) // 2)
    pairwise_rows = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            m1, m2 = model_names[i], model_names[j]
            v1 = model_results[m1]["fold_metrics"][metric].dropna().values if metric in model_results[m1]["fold_metrics"].columns else np.array([])
            v2 = model_results[m2]["fold_metrics"][metric].dropna().values if metric in model_results[m2]["fold_metrics"].columns else np.array([])
            min_len = min(len(v1), len(v2))
            if min_len < 2:
                pairwise_rows.append({"model_1": m1, "model_2": m2, "p_value": np.nan,
                                       "p_bonferroni": np.nan, "test": "insufficient data", "significant": False})
                continue
            v1, v2 = v1[:min_len], v2[:min_len]
            diff = v1 - v2
            p, test_used = np.nan, ""
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    _, p = wilcoxon(v1, v2, method="exact")
                    test_used = "Wilcoxon"
            except Exception:
                pass
            if np.isnan(p):
                try:
                    from scipy.stats import binom_test
                    n_pos = int(np.sum(diff > 0))
                    n_nz = int(np.sum(diff != 0))
                    if n_nz > 0:
                        p = float(binom_test(min(n_pos, n_nz - n_pos), n_nz, 0.5))
                        test_used = "sign test"
                    else:
                        test_used = "all ties"
                except Exception:
                    test_used = "failed"
            pc = min(float(p) * n_pairs, 1.0) if not np.isnan(p) else np.nan
            sig = (not np.isnan(pc)) and (pc < alpha)
            pairwise_rows.append({"model_1": m1, "model_2": m2,
                                   "p_value": round(float(p), 4) if not np.isnan(p) else np.nan,
                                   "p_bonferroni": round(float(pc), 4) if not np.isnan(pc) else np.nan,
                                   "test": test_used, "significant": sig})
            print("  " + m1 + " vs " + m2 + " p=" + str(round(float(p), 4) if not np.isnan(p) else float("nan")) + " corrected=" + str(round(float(pc), 4) if not np.isnan(pc) else float("nan")) + " sig=" + ("YES" if sig else "no"))

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df.to_csv("results/model_comparison_pairwise_" + metric + ".csv", index=False)
    return summary_df, pairwise_df

def run_all_experiments(
    df,
    target_columns,
    categorical_cols,
    columns_to_impute,
    age_col="CURRENT_AGE",
    event_col="EVENT",
    n_bootstrap=1000,
    save_shap=True,
):
    os.makedirs("results", exist_ok=True)

    print("Creating folds ...")
    folds, strat_label = create_folds(
        df, age_col=age_col, event_col=event_col,
        n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS
    )
    print("Total folds: " + str(len(folds)))

    all_results = {}

    for model_name in ["coxph", "rsf", "gbsa", "xst", "c-gbsa"]:
        print("")
        print("=" * 60)
        print("Running: " + model_name)
        print("=" * 60)
        try:
            res = run_survival_pipeline(
                df=df,
                target_columns=target_columns,
                model_name=model_name,
                folds=folds,
                categorical_cols=categorical_cols,
                columns_to_impute=columns_to_impute,
                n_bootstrap=n_bootstrap,
                save_shap=save_shap,
            )
            all_results[model_name] = res
        except Exception as e:
            print("ERROR running " + model_name + ": " + str(e))

    print("")
    print("=" * 60)
    print("Running: catboost")
    print("=" * 60)
    try:
        res_cb = run_catboost_pipeline(
            df=df,
            target_columns=target_columns,
            folds=folds,
            categorical_cols=categorical_cols,
            columns_to_impute=columns_to_impute,
            n_bootstrap=n_bootstrap,
        )
        all_results["catboost"] = res_cb
    except Exception as e:
        print("ERROR running catboost: " + str(e))

    print("")
    print("=" * 60)
    print("Generating comparison plots ...")
    print("=" * 60)

    plot_brier_curves(all_results)
    plot_calibration_curves(all_results)

    for metric in ["c_index", "ibs", "mae", "f1", "accuracy"]:
        try:
            compare_models(all_results, metric=metric)
        except Exception as e:
            print("Comparison failed for " + metric + ": " + str(e))

    print("")
    print("Computing SHAP consistency per model ...")
    shap_consistency = {}
    for name in all_results:
        n_folds = len(all_results[name]["fold_metrics"])
        try:
            shap_consistency[name] = compute_shap_consistency(name, n_folds)
            print(name + " SHAP consistency:")
            print(shap_consistency[name][["n_folds_present", "pct_folds"]].head(15).to_string())
        except Exception as e:
            print("SHAP consistency failed for " + name + ": " + str(e))

    print("")
    print("Computing cross-model SHAP agreement ...")
    model_names_with_shap = [n for n in all_results if len(all_results[n]["shap_values"]) > 0]
    if model_names_with_shap:
        try:
            agreement = compute_cross_model_shap_agreement(
                model_names_with_shap,
                n_folds=len(folds)
            )
            print(agreement.head(20).to_string())
        except Exception as e:
            print("Cross-model SHAP failed: " + str(e))

    print("")
    print("All experiments complete.")
    print("Results saved to results/ directory.")
    return all_results, folds

from lifelines import WeibullAFTFitter, KaplanMeierFitter


def run_weibull_aft_pipeline(
    df,
    target_columns,
    folds,
    categorical_cols=None,
    columns_to_impute=None,
    n_bootstrap=1000,
):
    if categorical_cols is None:
        categorical_cols = []

    x = df.drop(target_columns, axis=1)
    y = df[target_columns]
    model_name = "weibull_aft"
    os.makedirs("results/" + model_name, exist_ok=True)

    fold_metrics_list = []
    fold_bootstrap_list = []
    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    y_event_prob = []
    surv_train_all, surv_test_all = [], []
    brier_curves_all = []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("Weibull AFT fold " + str(i + 1) + "/" + str(len(folds)) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        x_train, x_test = encode_categoricals(x_train, x_test, categorical_cols)

        event_train = np.where(
            y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        event_test = np.where(
            y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_train = y_train["TIME_IN_DAYS"].astype(float).values
        time_test = y_test["TIME_IN_DAYS"].astype(float).values

        # Build training DataFrame for lifelines
        train_df = x_train.copy()
        train_df["TIME_IN_DAYS"] = time_train
        train_df["EVENT"] = event_train

        test_df = x_test.copy()

        try:
            aft = WeibullAFTFitter(penalizer=0.1)
            aft.fit(
                train_df,
                duration_col="TIME_IN_DAYS",
                event_col="EVENT",
            )

            # Task 1: survival probability at horizon
            surv_funcs = aft.predict_survival_function(test_df)
            risk_prob = np.array([
                1.0 - float(surv_funcs[col].iloc[
                    np.searchsorted(surv_funcs.index, HORIZON_DAYS, side="right") - 1
                ])
                for col in surv_funcs.columns
            ])
            risk_prob = np.clip(risk_prob, 0, 1)

            # Task 2: predicted median survival time
            time_pred = aft.predict_median(test_df).values
            time_pred = np.clip(time_pred, 0, HORIZON_DAYS)
            event_pred = (time_pred <= HORIZON_DAYS).astype(int)

            surv_train = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
            surv_test = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])

            # Build survival matrix for Brier score
            time_points = np.linspace(time_test.min(), time_test.max(), 100)
            surv_matrix = np.zeros((len(test_df), len(time_points)))
            for j, t in enumerate(time_points):
                idx_t = np.searchsorted(surv_funcs.index, t, side="right") - 1
                idx_t = max(0, min(idx_t, len(surv_funcs.index) - 1))
                surv_matrix[:, j] = surv_funcs.iloc[idx_t].values

            brier_times, brier_vals = compute_brier_curve(
                surv_train, surv_test, surv_matrix, time_points
            )
            
            brier_curves_all.append({"times": brier_times, "scores": brier_vals})

            fold_m = compute_fold_metrics(
                event_test, time_test, event_pred, time_pred,
                risk_prob, surv_train, surv_test, surv_matrix, time_points
            )
        except Exception as e:
            print("  Weibull AFT failed fold " + str(i + 1) + ": " + str(e))
            fold_m = {
                "c_index": np.nan, "c_index_ipcw": np.nan, "ibs": np.nan,
                "mae": np.nan, "accuracy": np.nan, "f1": np.nan,
            }
            risk_prob = np.full(len(event_test), 0.5)
            time_pred = np.full(len(event_test), float(np.median(time_train)))
            event_pred = np.zeros(len(event_test), dtype=int)
            surv_train = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
            surv_test = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])
            brier_curves_all.append({"times": np.array([]), "scores": np.array([])})

        fold_m["fold"] = i + 1
        fold_metrics_list.append(fold_m)

        boot_m = bootstrap_metrics(
            event_test, time_test, event_pred, time_pred,
            risk_prob, surv_train, surv_test,
            np.zeros((len(event_test), 1)),
            np.array([float(np.median(time_test))]),
            n_bootstrap=n_bootstrap
        )
        boot_m["fold"] = i + 1
        fold_bootstrap_list.append(boot_m)

        y_event_true.append(event_test)
        y_time_true.append(time_test)
        y_event_train.append(event_train)
        y_time_train.append(time_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        y_event_prob.append(risk_prob)
        surv_train_all.append(surv_train)
        surv_test_all.append(surv_test)

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    fold_metrics_df.to_csv("results/" + model_name + "/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv("results/" + model_name + "/fold_bootstrap_ci.csv", index=False)

    return {
        "model_name"      : model_name,
        "fold_metrics"    : fold_metrics_df,
        "fold_bootstrap"  : fold_bootstrap_df,
        "best_params"     : pd.DataFrame(),
        "y_event_true"    : y_event_true,
        "y_time_true"     : y_time_true,
        "y_event_train"   : y_event_train,
        "y_time_train"    : y_time_train,
        "y_event_pred"    : y_event_pred,
        "y_time_pred"     : y_time_pred,
        "y_event_prob"    : y_event_prob,
        "risks"           : y_event_prob,
        "surv_curves"     : [],
        "time_ranges"     : [],
        "surv_train"      : surv_train_all,
        "surv_test"       : surv_test_all,
        "brier_curves"    : brier_curves_all,
        "shap_values"     : [],
        "test_sets"       : [],
        "baseline_results": [],
    }


# def run_km_baseline_pipeline(
#     df,
#     target_columns,
#     folds,
#     columns_to_impute=None,
#     n_bootstrap=1000,
# ):
#     x = df.drop(target_columns, axis=1)
#     y = df[target_columns]
#     model_name = "km_baseline"
#     os.makedirs("results/" + model_name, exist_ok=True)

#     fold_metrics_list = []
#     fold_bootstrap_list = []
#     y_event_true, y_time_true = [], []
#     y_event_train, y_time_train = [], []
#     y_event_pred, y_time_pred = [], []
#     y_event_prob = []
#     surv_train_all, surv_test_all = [], []

#     for i, (train_idx, test_idx) in enumerate(folds):
#         print("KM baseline fold " + str(i + 1) + "/" + str(len(folds)) + " ...")

#         x_train = x.iloc[train_idx].copy()
#         x_test = x.iloc[test_idx].copy()
#         y_train = y.iloc[train_idx]
#         y_test = y.iloc[test_idx]

#         if columns_to_impute is not None:
#             x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

#         event_train = np.where(
#             y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
#         )
#         event_test = np.where(
#             y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
#         )
#         time_train = y_train["TIME_IN_DAYS"].astype(float).values
#         time_test = y_test["TIME_IN_DAYS"].astype(float).values

#         # Fit KM on training fold only
#         kmf = KaplanMeierFitter()
#         kmf.fit(time_train, event_train)

#         # Assign the same population risk to every test patient
#         t_idx = np.searchsorted(
#             kmf.survival_function_.index, HORIZON_DAYS, side="right"
#         ) - 1
#         t_idx = max(0, min(t_idx, len(kmf.survival_function_) - 1))
#         pop_risk = float(
#             1.0 - kmf.survival_function_.iloc[t_idx].values[0]
#         )
#         risk_prob = np.full(len(event_test), pop_risk)

#         # Task 2: predict population median survival time for everyone
#         median_surv = float(kmf.median_survival_time_)
#         if np.isnan(median_surv):
#             median_surv = float(np.median(time_train))
#         time_pred = np.full(len(event_test), median_surv)
#         event_pred = (time_pred <= HORIZON_DAYS).astype(int)
        
#         surv_train = make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
#         surv_test = make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])

#         fold_m = compute_fold_metrics(
#             event_test, time_test, event_pred, time_pred,
#             risk_prob, surv_train, surv_test,
#             np.zeros((len(event_test), 1)),
#             np.array([float(np.median(time_test))]),
#         )
#         fold_m["fold"] = i + 1
#         fold_m["km_pop_risk"] = round(pop_risk, 3)
#         fold_m["km_median_days"] = round(median_surv, 1)
#         fold_metrics_list.append(fold_m)

#         boot_m = {"fold": i + 1,
#                   "c_index_lo": np.nan, "c_index_hi": np.nan,
#                   "ibs_lo": np.nan, "ibs_hi": np.nan,
#                   "mae_lo": np.nan, "mae_hi": np.nan}
#         fold_bootstrap_list.append(boot_m)

#         y_event_true.append(event_test)
#         y_time_true.append(time_test)
#         y_event_train.append(event_train)
#         y_time_train.append(time_train)
#         y_event_pred.append(event_pred)
#         y_time_pred.append(time_pred)
#         y_event_prob.append(risk_prob)
#         surv_train_all.append(surv_train)
#         surv_test_all.append(surv_test)

#     fold_metrics_df = pd.DataFrame(fold_metrics_list)
#     fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
#     fold_metrics_df.to_csv("results/" + model_name + "/fold_metrics.csv", index=False)
#     fold_bootstrap_df.to_csv("results/" + model_name + "/fold_bootstrap_ci.csv", index=False)

#     print("KM baseline note: C-index will be ~0.5 by design (no individual features used).")
#     print("Population risk per fold:")
#     print(fold_metrics_df[["fold", "km_pop_risk", "km_median_days"]].to_string(index=False))

#     return {
#         "model_name"      : model_name,
#         "fold_metrics"    : fold_metrics_df,
#         "fold_bootstrap"  : fold_bootstrap_df,
#         "best_params"     : pd.DataFrame(),
#         "y_event_true"    : y_event_true,
#         "y_time_true"     : y_time_true,
#         "y_event_train"   : y_event_train,
#         "y_time_train"    : y_time_train,
#         "y_event_pred"    : y_event_pred,
#         "y_time_pred"     : y_time_pred,
#         "y_event_prob"    : y_event_prob,
#         "risks"           : y_event_prob,
#         "surv_curves"     : [],
#         "time_ranges"     : [],
#         "surv_train"      : surv_train_all,
#         "surv_test"       : surv_test_all,
#         "brier_curves"    : [],
#         "shap_values"     : [],
#         "test_sets"       : [],
#         "baseline_results": [],
#     }

def run_km_baseline_pipeline(
    df,
    target_columns,
    folds,
    columns_to_impute=None,
    n_bootstrap=1000,
):
    x = df.drop(target_columns, axis=1)
    y = df[target_columns]
    model_name = "km_baseline"
    os.makedirs("results/" + model_name, exist_ok=True)

    fold_metrics_list = []
    fold_bootstrap_list = []
    y_event_true, y_time_true = [], []
    y_event_train, y_time_train = [], []
    y_event_pred, y_time_pred = [], []
    y_event_prob = []
    surv_train_all, surv_test_all = [], []

    for i, (train_idx, test_idx) in enumerate(folds):
        print("KM baseline fold " + str(i + 1) + "/" + str(len(folds)) + " ...")

        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if columns_to_impute is not None:
            x_train, x_test = impute_fold(x_train, x_test, columns_to_impute)

        event_train = np.where(
            y_train["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        event_test = np.where(
            y_test["EVENT"].astype(str).str.strip() == "True", 1, 0
        )
        time_train = y_train["TIME_IN_DAYS"].astype(float).values
        time_test = y_test["TIME_IN_DAYS"].astype(float).values

        # Fit KM on training fold only
        kmf = KaplanMeierFitter()
        kmf.fit(time_train, event_train)

        # Population risk at horizon for all test patients
        km_sf = kmf.survival_function_
        t_idx = np.searchsorted(km_sf.index, HORIZON_DAYS, side="right") - 1
        t_idx = max(0, min(t_idx, len(km_sf) - 1))
        pop_risk = float(1.0 - km_sf.iloc[t_idx].values[0])
        pop_risk = float(np.clip(pop_risk, 1e-6, 1 - 1e-6))

        # Predicted median survival time for everyone
        median_surv = float(kmf.median_survival_time_)
        if np.isnan(median_surv) or np.isinf(median_surv):
            median_surv = float(np.median(time_train))
        median_surv = float(np.clip(median_surv, 0, HORIZON_DAYS))

        risk_prob = np.full(len(event_test), pop_risk)
        time_pred = np.full(len(event_test), median_surv)
        event_pred = (time_pred <= HORIZON_DAYS).astype(int)

        # Compute only metrics valid for a null model
        # C-index will be ~0.5 by construction - compute but note it
        sw = np.where((event_test == 0) & (event_pred == 0), 0, 1)
        mae = float(mean_absolute_error(time_test, time_pred, sample_weight=sw))
        acc = float(accuracy_score(event_test, event_pred))
        f1 = float(f1_score(event_test, event_pred, zero_division=0))

        try:
            ci, _, _, _, _ = concordance_index_censored(
                event_test == 1,
                time_test,
                risk_prob + np.random.uniform(-1e-8, 1e-8, size=len(risk_prob))
            )
            ci = float(ci)
        except Exception:
            ci = 0.5
            
        brier = float(np.mean((risk_prob - event_test.astype(float)) ** 2))

        fold_m = {
            "fold"          : i + 1,
            "c_index"       : round(ci, 3),
            "c_index_ipcw"  : np.nan,
            "ibs"           : np.nan,
            "mae"           : round(mae, 3),
            "accuracy"      : round(acc, 3),
            "f1"            : round(f1, 3),
            "brier_score"   : round(brier, 4),
            "km_pop_risk"   : round(pop_risk, 3),
            "km_median_days": round(median_surv, 1),
        }
        fold_metrics_list.append(fold_m)

        fold_bootstrap_list.append({
            "fold": i + 1,
            "c_index_lo": np.nan, "c_index_hi": np.nan,
            "ibs_lo": np.nan, "ibs_hi": np.nan,
            "mae_lo": np.nan, "mae_hi": np.nan,
        })

        y_event_true.append(event_test)
        y_time_true.append(time_test)
        y_event_train.append(event_train)
        y_time_train.append(time_train)
        y_event_pred.append(event_pred)
        y_time_pred.append(time_pred)
        y_event_prob.append(risk_prob)
        surv_train_all.append(
            make_survival_array(y_train["EVENT"], y_train["TIME_IN_DAYS"])
        )
        surv_test_all.append(
            make_survival_array(y_test["EVENT"], y_test["TIME_IN_DAYS"])
        )

    fold_metrics_df = pd.DataFrame(fold_metrics_list)
    fold_bootstrap_df = pd.DataFrame(fold_bootstrap_list)
    fold_metrics_df.to_csv("results/" + model_name + "/fold_metrics.csv", index=False)
    fold_bootstrap_df.to_csv(
        "results/" + model_name + "/fold_bootstrap_ci.csv", index=False
    )

    print("KM baseline complete.")
    print("Note: C-index ~0.5 by design - no individual features used.")
    print("Population risk and median survival per fold:")
    print(
        fold_metrics_df[["fold", "km_pop_risk", "km_median_days", "c_index", "mae"]]
        .to_string(index=False)
    )

    return {
        "model_name"      : model_name,
        "fold_metrics"    : fold_metrics_df,
        "fold_bootstrap"  : fold_bootstrap_df,
        "best_params"     : pd.DataFrame(),
        "y_event_true"    : y_event_true,
        "y_time_true"     : y_time_true,
        "y_event_train"   : y_event_train,
        "y_time_train"    : y_time_train,
        "y_event_pred"    : y_event_pred,
        "y_time_pred"     : y_time_pred,
        "y_event_prob"    : y_event_prob,
        "risks"           : y_event_prob,
        "surv_curves"     : [],
        "time_ranges"     : [],
        "surv_train"      : surv_train_all,
        "surv_test"       : surv_test_all,
        "brier_curves"    : [],
        "shap_values"     : [],
        "test_sets"       : [],
        "baseline_results": [],
    }


import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve


def compute_calibration_metrics(event_true, event_prob, n_bins=10):
    event_true = np.array(event_true)
    event_prob = np.clip(np.array(event_prob), 1e-6, 1 - 1e-6)

    # Expected Calibration Error (ECE)
    frac_pos, mean_pred = calibration_curve(
        event_true, event_prob,
        n_bins=n_bins, strategy="quantile"
    )
    bin_sizes = np.array([
        np.sum(
            (event_prob >= (mean_pred[i] - 0.05)) &
            (event_prob < (mean_pred[i] + 0.05))
        )
        for i in range(len(mean_pred))
    ])
    ece = float(np.sum(
        bin_sizes / len(event_prob) * np.abs(frac_pos - mean_pred)
    ))

    # Calibration slope and intercept
    # Regress observed event on log-odds of predicted probability
    log_odds = np.log(event_prob / (1 - event_prob))
    cal_model = LogisticRegression(fit_intercept=True, C=1e6, solver="lbfgs")
    cal_model.fit(log_odds.reshape(-1, 1), event_true)
    slope = float(cal_model.coef_[0][0])
    intercept = float(cal_model.intercept_[0])

    # Brier score
    brier = float(np.mean((event_prob - event_true) ** 2))

    return {
        "ece"          : round(ece, 4),
        "cal_slope"    : round(slope, 3),
        "cal_intercept": round(intercept, 3),
        "brier_score"  : round(brier, 4),
    }


def compute_calibration_metrics_all_models(all_model_results, n_bins=10):
    rows = []
    for name, res in all_model_results.items():
        if not res["y_event_prob"] or not res["y_event_true"]:
            continue
        all_probs = np.concatenate(res["y_event_prob"])
        all_true = np.concatenate(res["y_event_true"])
        if len(all_probs) == 0:
            continue
        try:
            metrics = compute_calibration_metrics(all_true, all_probs, n_bins)
            metrics["model"] = name
            rows.append(metrics)
        except Exception as e:
            print("Calibration metrics failed for " + name + ": " + str(e))

    result = pd.DataFrame(rows)[
        ["model", "ece", "cal_slope", "cal_intercept", "brier_score"]
    ].sort_values("ece")

    print("=" * 55)
    print("Calibration metrics (pooled across all folds)")
    print("=" * 55)
    print("ECE: Expected Calibration Error (lower is better)")
    print("Slope: 1.0 = perfect, <1 = overconfident, >1 = underconfident")
    print("Intercept: 0.0 = perfect calibration-in-the-large")
    print("")
    print(result.to_string(index=False))
    result.to_csv("results/calibration_metrics.csv", index=False)
    return result


import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


def find_representative_patients(
    shap_values_list,
    test_sets_list,
    event_true_list,
    time_true_list,
    model_name,
):
    # Concatenate across all folds
    all_shap = np.concatenate(shap_values_list, axis=0)
    all_x = pd.concat(test_sets_list, axis=0).reset_index(drop=True)
    all_events = np.concatenate(event_true_list)
    all_times = np.concatenate(time_true_list)

    # Find the event patient with highest absolute SHAP magnitude
    # (most clearly predicted to lose ambulation)
    event_mask = all_events == 1
    if event_mask.sum() > 0:
        event_shap_mag = np.abs(all_shap[event_mask]).sum(axis=1)
        event_idx = np.where(event_mask)[0][np.argmax(event_shap_mag)]
    else:
        event_idx = 0

    # Find the censored patient with lowest absolute SHAP magnitude
    # (most clearly predicted to remain ambulatory)
    cens_mask = all_events == 0
    if cens_mask.sum() > 0:
        cens_shap_mag = np.abs(all_shap[cens_mask]).sum(axis=1)
        cens_idx = np.where(cens_mask)[0][np.argmin(cens_shap_mag)]
    else:
        cens_idx = 1

    return {
        "shap_values"   : all_shap,
        "x_data"        : all_x,
        "event_idx"     : int(event_idx),
        "censored_idx"  : int(cens_idx),
        "event_time"    : float(all_times[event_idx]),
        "censored_time" : float(all_times[cens_idx]),
    }


def plot_force_bar(
    ax, shap_vals, feature_names, base_value,
    patient_label, outcome_label, top_n=6
):
    # Sort by absolute value, keep top_n
    abs_shap = np.abs(shap_vals)
    top_idx = np.argsort(abs_shap)[::-1][:top_n]
    top_shap = shap_vals[top_idx]
    top_names = [feature_names[i] for i in top_idx]

    prediction = base_value + shap_vals.sum()

    # Build cumulative bars from base value
    pos = base_value
    bar_data = []
    for name, val in zip(top_names, top_shap):
        bar_data.append((pos, val, name))
        pos += val

    remaining = shap_vals.sum() - top_shap.sum()
    if abs(remaining) > 0.01:
        bar_data.append((pos, remaining, "other features"))

    # Draw horizontal bars
    y_positions = list(range(len(bar_data)))
    for y, (start, width, name) in zip(y_positions, bar_data):
        color = "#E24B4A" if width > 0 else "#378ADD"
        ax.barh(
            y, width, left=start,
            color=color, alpha=0.85, height=0.6,
            edgecolor="white", linewidth=0.5
        )
        # Feature label
        label_x = start + width / 2
        ax.text(
            label_x, y, name,
            ha="center", va="center",
            fontsize=7, color="white", fontweight="bold"
        )

    # Base value and prediction markers
    ax.axvline(base_value, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(prediction, color="black", linestyle="-", linewidth=1.5)

    ax.set_yticks([])
    ax.set_xlabel("SHAP value (log odds)", fontsize=8)
    ax.set_title(
        patient_label + "  |  " + outcome_label +
        "  |  f(x) = " + str(round(prediction, 2)) +
        "  |  base = " + str(round(base_value, 2)),
        fontsize=9, pad=4
    )

    red_patch = mpatches.Patch(color="#E24B4A", alpha=0.85, label="Increases risk")
    blue_patch = mpatches.Patch(color="#378ADD", alpha=0.85, label="Decreases risk")
    ax.legend(handles=[red_patch, blue_patch], fontsize=7, loc="lower right")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)
    
def plot_combined_shap_figure(
    best_model_name,
    all_model_results,
    n_folds,
    top_n_waterfall=6,
    top_n_beeswarm=15,
    save_dir="results",
):
    res = all_model_results[best_model_name]

    if not res["shap_values"] or not res["test_sets"]:
        print("No SHAP values available for " + best_model_name)
        return

    # Concatenate SHAP and test data across folds
    all_shap = np.concatenate(res["shap_values"], axis=0)
    all_x = pd.concat(res["test_sets"], axis=0).reset_index(drop=True)
    all_events = np.concatenate(res["y_event_true"])
    all_times = np.concatenate(res["y_time_true"])
    feature_names = all_x.columns.tolist()
    base_value = 0.0  # KernelExplainer uses 0 as base by default

    # Get representative patients
    rep = find_representative_patients(
        res["shap_values"], res["test_sets"],
        res["y_event_true"], res["y_time_true"],
        best_model_name
    )

    # Build figure with GridSpec
    fig = plt.figure(figsize=(16, 18))
    gs = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    # Panel A: Beeswarm (global SHAP summary)
    ax_bee = fig.add_subplot(gs[0, :])
    mean_abs_shap = np.abs(all_shap).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:top_n_beeswarm]
    top_names = [feature_names[i] for i in top_idx]
    top_shap_all = all_shap[:, top_idx]

    for j, (name, shap_col) in enumerate(
        zip(reversed(top_names), reversed(top_shap_all.T))
    ):
        y_jitter = np.random.uniform(-0.3, 0.3, size=len(shap_col))
        colors = ["#E24B4A" if v > 0 else "#378ADD" for v in shap_col]
        ax_bee.scatter(
            shap_col,
            np.full_like(shap_col, j) + y_jitter,
            c=colors, alpha=0.4, s=8
        )
    ax_bee.set_yticks(range(top_n_beeswarm))
    ax_bee.set_yticklabels(list(reversed(top_names)), fontsize=8)
    ax_bee.axvline(0, color="black", linewidth=0.8)
    ax_bee.set_xlabel("SHAP value", fontsize=9)
    ax_bee.set_title(
        "Panel A - Global feature importance (" + best_model_name + ")",
        fontsize=10, fontweight="bold"
    )
    ax_bee.grid(True, axis="x", linestyle="--", alpha=0.3)

    # Panel B: Cross-model SHAP heatmap
    ax_heat = fig.add_subplot(gs[1, :])
    import seaborn as sns
    agreement_path = save_dir + "/shap_cross_model_agreement.csv"
    try:
        agreement = pd.read_csv(agreement_path, index_col=0)
        model_cols = [
            c for c in agreement.columns if c != "n_models"
        ]
        sns.heatmap(
            agreement[model_cols].astype(float).head(20),
            annot=True, fmt=".0f", cmap="Greens",
            ax=ax_heat, linewidths=0.3, vmin=0, vmax=1,
            cbar_kws={"label": "In top 10", "shrink": 0.6},
            annot_kws={"size": 7}
        )
        ax_heat.set_title(
            "Panel B - Cross-model SHAP feature agreement (top 20 features)",
            fontsize=10, fontweight="bold"
        )
        ax_heat.set_ylabel("Feature", fontsize=8)
        ax_heat.tick_params(axis="y", labelsize=7)
        ax_heat.tick_params(axis="x", labelsize=8)
    except Exception as e:
        ax_heat.text(0.5, 0.5, "Agreement data not found: " + str(e),
                     ha="center", va="center", transform=ax_heat.transAxes)

    # Panel C: Waterfall for LoA patient
    ax_loa = fig.add_subplot(gs[2, 0])
    plot_force_bar(
        ax=ax_loa,
        shap_vals=rep["shap_values"][rep["event_idx"]],
        feature_names=feature_names,
        base_value=base_value,
        patient_label="Panel C - LoA patient",
        outcome_label="TIME=" + str(int(rep["event_time"])) + " days",
        top_n=top_n_waterfall,
    )

    # Panel D: Waterfall for ambulatory patient
    ax_amb = fig.add_subplot(gs[2, 1])
    plot_force_bar(
        ax=ax_amb,
        shap_vals=rep["shap_values"][rep["censored_idx"]],
        feature_names=feature_names,
        base_value=base_value,
        patient_label="Panel D - Ambulatory patient",
        outcome_label="TIME=" + str(int(rep["censored_time"])) + " days",
        top_n=top_n_waterfall,
    )

    plt.suptitle(
        "SHAP explainability analysis - " + best_model_name,
        fontsize=12, fontweight="bold", y=0.98
    )
    save_path = save_dir + "/figure_shap_combined.png"
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    print("Combined SHAP figure saved to " + save_path)
    return fig    