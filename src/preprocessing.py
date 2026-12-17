import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test, multivariate_logrank_test
    from lifelines.statistics import proportional_hazard_test
    from lifelines import CoxPHFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    warnings.warn("lifelines not installed  Steps 5, 6, 8 will be skipped.")
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_SM = True
except ImportError:
    HAS_SM = False
    warnings.warn("statsmodels not installed  VIF in Step 7 will be skipped.")
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test, multivariate_logrank_test
    from lifelines.statistics import proportional_hazard_test
    from lifelines import CoxPHFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False
    warnings.warn("lifelines not installed  Steps 5, 6, 8 will be skipped.")
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_SM = True
except ImportError:
    HAS_SM = False
    warnings.warn("statsmodels not installed  VIF in Step 7 will be skipped.")

def step1_data_audit(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Audit every feature for dtype, inferred type, unique values, and
    suspected misencoding.
 
    Flags
    -----
    - 'categorical?' : numeric dtype but d10 unique values
      (likely binary/ordinal stored as int, e.g. 0/1 steroid use)
    - 'numerical?'   : object dtype whose values are all parseable as numbers
      (likely continuous stored as string, e.g. '342.5' for 6MWD)
 
    Returns
    -------
    DataFrame with one row per feature  save or review manually.
    """
    rows = []
    for col in df.columns:
        if col in ("EVENT", "TIME"):
            continue
 
        dtype    = str(df[col].dtype)
        n_unique = df[col].nunique(dropna=True)
        missing  = round(df[col].isna().mean() * 100, 1)
        sample   = df[col].dropna().unique()[:5].tolist()
 
        if pd.api.types.is_numeric_dtype(df[col]):
            inferred = "categorical?" if n_unique <= 10 else "numerical"
        else:
            try:
                pd.to_numeric(df[col].dropna())
                inferred = "numerical?"
            except (ValueError, TypeError):
                inferred = "categorical"
 
        rows.append({
            "feature"      : col,
            "dtype"        : dtype,
            "inferred_type": inferred,
            "n_unique"     : n_unique,
            "missing_%"    : missing,
            "sample_values": sample,
        })
 
    audit = pd.DataFrame(rows).sort_values("inferred_type").reset_index(drop=True)
 
    if verbose:
        print("=" * 60)
        print("STEP 1  Data audit and encoding review")
        print("=" * 60)
        print(f"Total features    : {len(audit)}")
        print(f"Numerical         : {(audit.inferred_type == 'numerical').sum()}")
        print(f"Categorical       : {(audit.inferred_type == 'categorical').sum()}")
        print(f"  Suspected misencoded (numerical?): "
              f"{(audit.inferred_type == 'numerical?').sum()}")
        print(f"  Suspected misencoded (categorical?): "
              f"{(audit.inferred_type == 'categorical?').sum()}")
 
        mis_num = audit[audit.inferred_type == "numerical?"]
        mis_cat = audit[audit.inferred_type == "categorical?"]
 
        if not mis_num.empty:
            print("\n--- Object columns that look numeric (should be float) ---")
            print(mis_num[["feature", "n_unique", "sample_values"]].to_string(index=False))
 
        if not mis_cat.empty:
            print("\n--- Numeric columns with d10 unique values (check if categorical) ---")
            print(mis_cat[["feature", "n_unique", "sample_values"]].to_string(index=False))
 
    return audit
    
def check_age_missingness(df, features, age_col="CURRENT_AGE"):
    rows = []
    for col in features:
        if col not in df.columns:
            continue
        missing_mask = df[col].isna()
        age_missing = df.loc[missing_mask, age_col].describe()
        age_present = df.loc[~missing_mask, age_col].describe()
        rows.append({
            "feature"           : col,
            "missing_%"         : round(missing_mask.mean() * 100, 1),
            "mean_age_missing"  : round(float(age_missing["mean"]), 1),
            "mean_age_present"  : round(float(age_present["mean"]), 1),
            "age_diff"          : round(float(age_missing["mean"]) - float(age_present["mean"]), 1),
        })
    result = pd.DataFrame(rows).sort_values("age_diff")
    print(result.to_string(index=False))
    return result    
    
def step2_data_quality(
    df: pd.DataFrame,
    patient_id_col: str = None,
    time_col: str = "TIME_IN_DAYS",
    event_col: str = "EVENT",
    verbose: bool = True,
) -> dict:
    """
    Check for data quality issues before any analysis.
 
    Checks performed
    ----------------
    - Duplicate rows
    - Duplicate patient IDs (if patient_id_col provided)
    - TIME_IN_DAYS: must be a positive integer, no missing values
    - EVENT: must be "True" or "False" strings, no other values
    - Columns that are entirely missing
    - Zero-variance columns (only one unique non-null value)
    - Near-duplicate column names (catches typos like Cystatin/Cystatine)
 
    Parameters
    ----------
    df             : prepared DataFrame (after manual cleaning)
    patient_id_col : column name for patient ID, if present
    time_col       : name of the time column (default: TIME_IN_DAYS)
    event_col      : name of the event column (default: EVENT)
 
    Returns
    -------
    dict of findings  review each entry before proceeding to Step 3.
    """
    issues = {}
    issues["duplicate_rows"] = int(df.duplicated().sum())
    
    if patient_id_col and patient_id_col in df.columns:
        issues["duplicate_patient_ids"] = int(df[patient_id_col].duplicated().sum())

        if time_col in df.columns:
            t = df[time_col]

            issues["TIME_missing"]     = int(t.isna().sum())
            issues["TIME_non_integer"] = int((t.dropna() != t.dropna().astype(int)).sum())
            issues["TIME_leq_zero"]    = int((t <= 0).sum())
            issues["TIME_negative"]    = int((t < 0).sum())
            issues["TIME_min"]         = int(t.min())
            issues["TIME_max"]         = int(t.max())
            issues["TIME_median"]      = float(t.median())

        # Cast to integer if not already
        if t.dtype != "int64":
            issues["TIME_dtype_warning"] = (
                f"TIME_IN_DAYS dtype is '{t.dtype}'  expected int64. "
                f"Consider: df['{time_col}'] = df['{time_col}'].astype('Int64')"
            )
            
    if event_col in df.columns:
        e = df[event_col]

        # Normalise to stripped strings for comparison
        e_str = e.astype(str).str.strip()

        valid_values     = {"True", "False"}
        invalid_mask     = ~e_str.isin(valid_values) & e.notna()
        invalid_values   = e_str[invalid_mask].unique().tolist()

        issues["EVENT_missing"]        = int(e.isna().sum())
        issues["EVENT_invalid_values"] = invalid_values
        issues["EVENT_n_invalid"]      = int(invalid_mask.sum())

        # Convert to boolean for summary stats
        e_bool = e_str.map({"True": True, "False": False})
        issues["EVENT_n_true"]         = int((e_bool == True).sum())
        issues["EVENT_n_false"]        = int((e_bool == False).sum())
        issues["EVENT_rate_pct"]       = round(
            (e_bool == True).sum() / e_bool.notna().sum() * 100, 1
        )
        issues["EVENT_censoring_pct"]  = round(
            (e_bool == False).sum() / e_bool.notna().sum() * 100, 1
        )
    
    all_missing = [c for c in df.columns if df[c].isna().all()]
        
    issues["fully_missing_columns"] = all_missing
    
    zero_var = [
        c for c in df.columns
        if c not in (time_col, event_col)
        and df[c].nunique(dropna=True) <= 1
    ]
    
    issues["zero_variance_columns"] = zero_var
    
    cols     = [c for c in df.columns if c not in (time_col, event_col)]
    cols_norm = [
        c.lower().replace(" ", "").replace("-", "").replace("_", "")
        for c in cols
    ]
    seen, near_dups = {}, []
    for orig, norm in zip(cols, cols_norm):
        if norm in seen:
            near_dups.append((seen[norm], orig))
        else:
            seen[norm] = orig
    issues["suspected_duplicate_columns"] = near_dups
    
    
    if verbose:
        print("=" * 60)
        print("STEP 2  Data quality checks")
        print("=" * 60)
        print(f"Rows                         : {len(df)}")
        print(f"Columns                      : {len(df.columns)}")
        print(f"Duplicate rows               : {issues['duplicate_rows']}")
 
        if patient_id_col:
            print(f"Duplicate patient IDs        : "
                  f"{issues.get('duplicate_patient_ids', 'N/A')}")
 
        if time_col in df.columns:
            print(f"\n{time_col}")
            print(f"  Missing                    : {issues['TIME_missing']}")
            print(f"  Non-integer values         : {issues['TIME_non_integer']}")
            print(f"  Values d 0                 : {issues['TIME_leq_zero']}")
            print(f"  Range (days)               : {issues['TIME_min']}  "
                  f"{issues['TIME_max']}")
            print(f"  Median (days)              : {issues['TIME_median']:.0f}")
            if "TIME_dtype_warning" in issues:
                print(f"    {issues['TIME_dtype_warning']}")
 
        if event_col in df.columns:
            print(f"\n{event_col}  (expected: 'True' / 'False' strings)")
            print(f"  Missing                    : {issues['EVENT_missing']}")
            print(f"  Invalid values             : "
                  f"{issues['EVENT_invalid_values'] or 'None'}")
            print(f"  True  (event / LoA)        : {issues['EVENT_n_true']}  "
                  f"({issues['EVENT_rate_pct']}%)")
            print(f"  False (censored)           : {issues['EVENT_n_false']}  "
                  f"({issues['EVENT_censoring_pct']}%)")
 
        print(f"\nFully missing columns        : "
              f"{issues['fully_missing_columns'] or 'None'}")
        print(f"Zero-variance columns        : "
              f"{issues['zero_variance_columns'] or 'None'}")
 
        if near_dups:
            print(f"  Suspected duplicate cols   : {near_dups}")
        else:
            print(f"Suspected duplicate cols     : None")
 
    return issues


def step3_missing_data(
    df: pd.DataFrame,
    mnar_features: list,
    time_col: str = "TIME_IN_DAYS",
    event_col: str = "EVENT",
    threshold_drop: float = 30.0,
    threshold_flag: float = 20.0,
    plot: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute missingness per feature, classify likely mechanism,
    correlate missingness with outcome, and recommend action.

    Parameters
    ----------
    df               : prepared DataFrame (after manual cleaning)
    mnar_features    : list of column names suspected to be MNAR.
    time_col         : time column name (default: TIME_IN_DAYS)
    event_col        : event column name (default: EVENT)
    threshold_drop   : missingness % above which DROP is recommended
    threshold_flag   : missingness % above which indicator is recommended

    Returns
    -------
    DataFrame with one row per feature containing:
    - n_missing, missing_%
    - mechanism (MNAR / MAR / MCAR)
    - action (DROP / IMPUTE + add indicator / IMPUTE (MICE) / Complete)
    - spearman_r_with_time: correlation between missingness indicator
      and TIME_IN_DAYS (negative = missing  shorter time  MNAR signal)
    - p_missing_vs_time: p-value of that correlation
    """

    # Parse EVENT safely (handles both string and boolean dtype) 
    if event_col in df.columns:
        e_raw = df[event_col]
        if e_raw.dtype == object:
            e_bool = e_raw.astype(str).str.strip().map(
                {"True": True, "False": False}
            ).astype("boolean")
        else:
            e_bool = e_raw.astype("boolean")
    else:
        e_bool = None

    # Feature columns (exclude outcome columns) 
    feature_cols = [c for c in df.columns if c not in (time_col, event_col)]

    rows = []
    for col in feature_cols:
        n_missing = int(df[col].isna().sum())
        pct       = df[col].isna().mean() * 100

        # Missingness mechanism 
        if col in mnar_features:
            mechanism = "MNAR (suspected)"
        elif pct < 5:
            mechanism = "MCAR (likely)"
        else:
            mechanism = "MAR (assumed)"

        # Recommended action
        if pct >= threshold_drop:
            action = "DROP"
        elif pct >= threshold_flag or "MNAR" in mechanism:
            action = "IMPUTE + add indicator"
        elif pct > 0:
            action = "IMPUTE (MICE)"
        else:
            action = "Complete"

        # Missingnessoutcome correlation 
        # Correlate binary missingness indicator (1=missing, 0=present)
        # with TIME_IN_DAYS. A significant negative correlation means
        # patients with missing values tend to have shorter follow-up
        #  supports MNAR classification.
        spearman_r, p_corr = np.nan, np.nan
        if time_col in df.columns and n_missing > 0 and n_missing < len(df):
            miss_indicator = df[col].isna().astype(int)
            time_vals      = df[time_col]
            complete_mask  = time_vals.notna()
            if complete_mask.sum() > 10:
                r, p = stats.spearmanr(
                    miss_indicator[complete_mask],
                    time_vals[complete_mask]
                )
                spearman_r = round(float(r), 3)
                p_corr     = round(float(p), 4)

        rows.append({
            "feature"            : col,
            "n_missing"          : n_missing,
            "missing_%"          : round(pct, 1),
            "mechanism"          : mechanism,
            "action"             : action,
            "spearman_r_with_time": spearman_r,
            "p_missing_vs_time"  : p_corr,
            "mnar_signal"        : (
                not np.isnan(spearman_r)
                and spearman_r < -0.15
                and p_corr < 0.05
            ),
        })

    result = (
        pd.DataFrame(rows)
        .sort_values("missing_%", ascending=False)
        .reset_index(drop=True)
    )

    # Upgrade mechanism to MNAR if correlation signal is strong 
    # Even if not in mnar_features list, flag statistically detected MNAR
    detected_mnar = result[
        result["mnar_signal"] & (result["mechanism"] != "MNAR (suspected)")
    ]["feature"].tolist()

    result.loc[result["mnar_signal"] &
               (result["mechanism"] != "MNAR (suspected)"),
               "mechanism"] = "MNAR (detected)"

    result.loc[result["mechanism"] == "MNAR (detected)", "action"] = \
        "IMPUTE + add indicator"

    # Verbose output 
    if verbose:
        print("=" * 60)
        print("STEP 3  Missing data analysis")
        print("=" * 60)
        print(f"Total features             : {len(result)}")
        print(f"Complete (no missing)      : {(result['missing_%'] == 0).sum()}")
        print(f"Any missing                : {(result['missing_%'] > 0).sum()}")
        print(f"Recommended DROP (>{threshold_drop}%)  : "
              f"{(result['action'] == 'DROP').sum()}")
        print(f"IMPUTE + indicator         : "
              f"{result['action'].str.startswith('IMPUTE + ').sum()}")
        print(f"IMPUTE (MICE) only         : "
              f"{(result['action'] == 'IMPUTE (MICE)').sum()}")

        print(f"\nMNAR breakdown:")
        print(f"  Suspected (passed in)    : "
              f"{(result['mechanism'] == 'MNAR (suspected)').sum()}")
        print(f"  Detected (correlation)   : "
              f"{(result['mechanism'] == 'MNAR (detected)').sum()}")
        if detected_mnar:
            print(f"   Newly detected MNAR features:")
            for f in detected_mnar:
                row = result[result["feature"] == f].iloc[0]
                print(f"     {f:<45} r={row['spearman_r_with_time']:>6}  "
                      f"p={row['p_missing_vs_time']}")

        print(f"\nTop 15 most missing features:")
        print(
            result.head(15)[[
                "feature", "missing_%", "mechanism",
                "spearman_r_with_time", "action"
            ]].to_string(index=False)
        )

    # Plots 
    if plot:
        to_plot = result[result["missing_%"] > 0].copy()

        if not to_plot.empty:

            # Plot 1: Missingness bar chart
            fig, ax = plt.subplots(figsize=(10, max(4, len(to_plot) * 0.22)))
            color_map = {
                "DROP"                   : "#E24B4A",
                "IMPUTE + add indicator" : "#EF9F27",
                "IMPUTE (MICE)"          : "#1D9E75",
            }
            colors = to_plot["action"].map(color_map).fillna("#888780")
            ax.barh(to_plot["feature"], to_plot["missing_%"], color=colors)
            ax.axvline(
                threshold_drop, color="#E24B4A",
                linestyle="--", linewidth=1,
                label=f"Drop threshold ({threshold_drop}%)"
            )
            ax.axvline(
                threshold_flag, color="#EF9F27",
                linestyle="--", linewidth=1,
                label=f"Flag threshold ({threshold_flag}%)"
            )

            # Legend for colours
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor="#E24B4A", label="DROP"),
                Patch(facecolor="#EF9F27", label="IMPUTE + indicator"),
                Patch(facecolor="#1D9E75", label="IMPUTE (MICE)"),
            ]
            ax.legend(handles=legend_elements, fontsize=9)
            ax.set_xlabel("Missing (%)")
            ax.set_title("Step 3  Missingness per feature")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

            # Plot 2: MissingnessTIME correlation for features with
            # any correlation signal
            corr_plot = result[
                result["spearman_r_with_time"].notna() &
                (result["missing_%"] > 0)
            ].sort_values("spearman_r_with_time")

            if not corr_plot.empty:
                fig, ax = plt.subplots(
                    figsize=(10, max(4, len(corr_plot) * 0.22))
                )
                bar_colors = corr_plot["spearman_r_with_time"].apply(
                    lambda r: "#E24B4A" if r < -0.15 else "#378ADD"
                )
                ax.barh(
                    corr_plot["feature"],
                    corr_plot["spearman_r_with_time"],
                    color=bar_colors
                )
                ax.axvline(0, color="black", linewidth=0.8)
                ax.axvline(
                    -0.15, color="#E24B4A",
                    linestyle="--", linewidth=1,
                    label="MNAR signal threshold (r = -0.15)"
                )
                ax.set_xlabel("Spearman r  (missingness vs TIME_IN_DAYS)")
                ax.set_title(
                    "Step 3  Missingnessoutcome correlation\n"
                    "Negative = missing patients have shorter follow-up (MNAR signal)"
                )
                ax.legend(fontsize=9)
                ax.invert_yaxis()
                plt.tight_layout()
                plt.show()

    return result


from matplotlib.patches import Patch

def step3_missing_data_event(
    df,
    mnar_features,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    threshold_drop=70.0,
    threshold_flag=30.0,
    mnar_r_threshold=0.15,
    mnar_p_threshold=0.05,
    plot=True,
    verbose=True,
):
    # Parse EVENT to numeric 0/1
    if event_col in df.columns:
        e_raw = df[event_col]
        if e_raw.dtype == object:
            e_numeric = (
                e_raw.astype(str).str.strip()
                .map({"True": 1, "False": 0})
                .astype("float64")
            )
        else:
            e_numeric = e_raw.astype("float64")
    else:
        e_numeric = None

    # TIME as numeric
    t_numeric = (
        pd.to_numeric(df[time_col], errors="coerce")
        if time_col in df.columns else None
    )

    # Feature columns excluding outcome columns
    feature_cols = [c for c in df.columns if c not in (time_col, event_col)]

    rows = []
    for col in feature_cols:
        n_missing = int(df[col].isna().sum())
        pct = df[col].isna().mean() * 100

        # A priori mechanism based on clinical knowledge
        if col in mnar_features:
            mechanism = "MNAR (suspected)"
        elif pct < 5:
            mechanism = "MCAR (likely)"
        else:
            mechanism = "MAR (assumed)"

        # Initial action recommendation
        if pct >= threshold_drop:
            action = "DROP"
        elif pct >= threshold_flag or "MNAR" in mechanism:
            action = "IMPUTE + add indicator"
        elif pct > 0:
            action = "IMPUTE (MICE)"
        else:
            action = "Complete"

        # Point-biserial correlation: missingness indicator vs EVENT
        pb_r, pb_p = np.nan, np.nan
        mwu_stat, mwu_p = np.nan, np.nan
        has_variance = 0 < n_missing < len(df)

        if has_variance and e_numeric is not None:
            miss_indicator = df[col].isna().astype(float)
            valid_mask = e_numeric.notna()

            if valid_mask.sum() > 10:
                r, p = stats.pointbiserialr(
                    miss_indicator[valid_mask],
                    e_numeric[valid_mask]
                )
                pb_r = round(float(r), 3)
                pb_p = round(float(p), 4)

            # Mann-Whitney U: TIME_IN_DAYS in missing vs present groups
            if t_numeric is not None:
                missing_group = t_numeric[df[col].isna()].dropna()
                present_group = t_numeric[df[col].notna()].dropna()
                if len(missing_group) >= 5 and len(present_group) >= 5:
                    u_stat, u_p = stats.mannwhitneyu(
                        missing_group, present_group,
                        alternative="two-sided"
                    )
                    mwu_stat = round(float(u_stat), 1)
                    mwu_p = round(float(u_p), 4)

        # MNAR signal driven by EVENT correlation
        mnar_signal = (
            not np.isnan(pb_r)
            and abs(pb_r) >= mnar_r_threshold
            and pb_p < mnar_p_threshold
        )

        rows.append({
            "feature"            : col,
            "n_missing"          : n_missing,
            "missing_%"          : round(pct, 1),
            "mechanism"          : mechanism,
            "action"             : action,
            "pb_r_miss_vs_event" : pb_r,
            "pb_p"               : pb_p,
            "mwu_p_time"         : mwu_p,
            "mnar_signal"        : mnar_signal,
        })

    result = (
        pd.DataFrame(rows)
        .sort_values("missing_%", ascending=False)
        .reset_index(drop=True)
    )

    # Upgrade statistically detected MNAR features
    detected_mnar_mask = (
        result["mnar_signal"]
        & (result["mechanism"] != "MNAR (suspected)")
    )
    detected_mnar = result.loc[detected_mnar_mask, "feature"].tolist()

    result.loc[detected_mnar_mask, "mechanism"] = "MNAR (detected)"
    result.loc[
        result["mechanism"] == "MNAR (detected)", "action"
    ] = "IMPUTE + add indicator"

    if verbose:
        print("=" * 60)
        print("STEP 3 - Missing data analysis")
        print("=" * 60)
        print("Total features          : " + str(len(result)))
        print("Complete (no missing)   : " + str((result["missing_%"] == 0).sum()))
        print("Any missing             : " + str((result["missing_%"] > 0).sum()))
        print("Recommended DROP        : " + str((result["action"] == "DROP").sum()))
        print("IMPUTE + indicator      : " + str(result["action"].str.startswith("IMPUTE + ").sum()))
        print("IMPUTE (MICE) only      : " + str((result["action"] == "IMPUTE (MICE)").sum()))
        print("")
        print("MNAR breakdown:")
        print("  Suspected (a priori)  : " + str((result["mechanism"] == "MNAR (suspected)").sum()))
        print("  Detected (EVENT corr) : " + str((result["mechanism"] == "MNAR (detected)").sum()))

        if detected_mnar:
            print("")
            print("Newly detected MNAR features (abs(r) >= " + str(mnar_r_threshold) + ", p < " + str(mnar_p_threshold) + "):")
            det = result[result["mechanism"] == "MNAR (detected)"]
            for _, row in det.iterrows():
                print("  " + str(row["feature"]) + "  r=" + str(row["pb_r_miss_vs_event"]) + "  p=" + str(row["pb_p"]))

        print("")
        print("Top 15 most missing features:")
        print(
            result.head(15)[[
                "feature", "missing_%", "mechanism",
                "pb_r_miss_vs_event", "pb_p", "mwu_p_time", "action"
            ]].to_string(index=False)
        )

    if plot:
        to_plot = result[result["missing_%"] > 0].copy()

        if not to_plot.empty:

            # Missingness bar chart coloured by recommended action
            fig, ax = plt.subplots(figsize=(10, max(4, len(to_plot) * 0.22)))
            color_map = {
                "DROP"                   : "#E24B4A",
                "IMPUTE + add indicator" : "#EF9F27",
                "IMPUTE (MICE)"          : "#1D9E75",
            }
            colors = to_plot["action"].map(color_map).fillna("#888780")
            ax.barh(to_plot["feature"], to_plot["missing_%"], color=colors)
            ax.axvline(threshold_drop, color="#E24B4A", linestyle="--", linewidth=1, label="Drop threshold (" + str(threshold_drop) + "%)")
            ax.axvline(threshold_flag, color="#EF9F27", linestyle="--", linewidth=1, label="Flag threshold (" + str(threshold_flag) + "%)")
            legend_elements = [
                Patch(facecolor="#E24B4A", label="DROP"),
                Patch(facecolor="#EF9F27", label="IMPUTE + indicator"),
                Patch(facecolor="#1D9E75", label="IMPUTE (MICE)"),
            ]
            ax.legend(handles=legend_elements, fontsize=9)
            ax.set_xlabel("Missing (%)")
            ax.set_title("Step 3 - Missingness per feature")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

            # Point-biserial r bar chart
            corr_plot = result[
                result["pb_r_miss_vs_event"].notna()
                & (result["missing_%"] > 0)
            ].sort_values("pb_r_miss_vs_event", ascending=False)

            if not corr_plot.empty:
                fig, ax = plt.subplots(figsize=(10, max(4, len(corr_plot) * 0.22)))
                bar_colors = corr_plot["pb_r_miss_vs_event"].apply(
                    lambda r: "#E24B4A" if abs(r) >= mnar_r_threshold else "#378ADD"
                )
                ax.barh(corr_plot["feature"], corr_plot["pb_r_miss_vs_event"], color=bar_colors)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.axvline(mnar_r_threshold, color="#E24B4A", linestyle="--", linewidth=1, label="MNAR threshold (abs(r) = " + str(mnar_r_threshold) + ")")
                ax.axvline(-mnar_r_threshold, color="#E24B4A", linestyle="--", linewidth=1)
                ax.set_xlabel("Point-biserial r (missingness indicator vs EVENT)")
                ax.set_title("Step 3 - Missingness vs EVENT (LoA) correlation\nPositive r = missing patients more likely to have LoA (MNAR signal)")
                ax.legend(fontsize=9)
                ax.invert_yaxis()
                plt.tight_layout()
                plt.show()

    return result

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def step4_univariate(
    df,
    continuous_cols,
    categorical_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    skew_threshold=1.0,
    rare_threshold=0.05,
    outlier_z_threshold=3.0,
    plot=True,
    verbose=True,
):
    if event_col in df.columns:
        e_raw = df[event_col]
        if e_raw.dtype == object:
            e_numeric = (
                e_raw.astype(str).str.strip()
                .map({"True": 1, "False": 0})
                .astype("float64")
            )
        else:
            e_numeric = e_raw.astype("float64")
    else:
        e_numeric = None

    t_numeric = (
        pd.to_numeric(df[time_col], errors="coerce")
        if time_col in df.columns else None
    )

    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    cont_rows = []
    for col in continuous_cols:
        s = df[col].dropna()
        if s.empty:
            continue

        s_vals = s.astype(float).values
        q1 = float(np.percentile(s_vals, 25))
        q3 = float(np.percentile(s_vals, 75))
        iqr = q3 - q1
        n_outliers_iqr = int(((s_vals < q1 - 1.5 * iqr) | (s_vals > q3 + 1.5 * iqr)).sum())
        n_outliers_z = int((np.abs(stats.zscore(s_vals)) > outlier_z_threshold).sum())
        skewness = float(pd.Series(s_vals).skew())
        kurt = float(pd.Series(s_vals).kurt())

        if len(s) <= 50:
            stat, p_norm = stats.shapiro(s)
            norm_test = "Shapiro-Wilk"
        else:
            stat, p_norm = stats.normaltest(s)
            norm_test = "D'Agostino"

        r_time, p_time = np.nan, np.nan
        if t_numeric is not None:
            valid = s.index.intersection(t_numeric.dropna().index)
            if len(valid) > 10:
                r_time, p_time = stats.spearmanr(s.loc[valid], t_numeric.loc[valid])
                r_time = round(float(r_time), 3)
                p_time = round(float(p_time), 4)

        r_event, p_event = np.nan, np.nan
        if e_numeric is not None:
            valid = s.index.intersection(e_numeric.dropna().index)
            if len(valid) > 10:
                r_event, p_event = stats.pointbiserialr(
                    e_numeric.loc[valid], s.loc[valid]
                )
                r_event = round(float(r_event), 3)
                p_event = round(float(p_event), 4)

        recommend_log = (skewness > skew_threshold and s.min() > 0)

        cont_rows.append({
            "feature"         : col,
            "n_valid"         : len(s),
            "mean"            : round(s.mean(), 3),
            "median"          : round(s.median(), 3),
            "std"             : round(s.std(), 3),
            "min"             : round(s.min(), 3),
            "max"             : round(s.max(), 3),
            "skewness"        : round(skewness, 3),
            "kurtosis"        : round(kurt, 3),
            "n_outliers_iqr"  : n_outliers_iqr,
            "n_outliers_z"    : n_outliers_z,
            "normality_test"  : norm_test,
            "p_normality"     : round(float(p_norm), 4),
            "r_with_time"     : r_time,
            "p_with_time"     : p_time,
            "r_with_event"    : r_event,
            "p_with_event"    : p_event,
            "flag_skewed"     : abs(skewness) > skew_threshold,
            "flag_non_normal" : float(p_norm) < 0.05,
            "flag_outliers"   : n_outliers_iqr > 0,
            "recommend_log"   : recommend_log,
        })

    cont_df = pd.DataFrame(cont_rows)
    
    cat_rows = []
    for col in categorical_cols:
        s = df[col].dropna()
        if s.empty:
            continue

        vc = s.value_counts()
        vc_pct = s.value_counts(normalize=True)
        n_rare = int((vc_pct < rare_threshold).sum())
        is_binary = s.nunique(dropna=True) == 2

        chi2_p = np.nan
        if e_numeric is not None:
            valid_idx = s.index.intersection(e_numeric.dropna().index)
            if len(valid_idx) > 10:
                ct = pd.crosstab(s.loc[valid_idx], e_numeric.loc[valid_idx])
                if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                    expected = ct.values.sum() * np.outer(
                        ct.sum(axis=1) / ct.values.sum(),
                        ct.sum(axis=0) / ct.values.sum()
                    )
                    if (expected >= 5).all():
                        chi2, chi2_p, _, _ = stats.chi2_contingency(ct)
                        chi2_p = round(float(chi2_p), 4)

        cat_rows.append({
            "feature"          : col,
            "n_valid"          : len(s),
            "n_categories"     : s.nunique(),
            "is_binary"        : is_binary,
            "most_common"      : str(vc.index[0]),
            "most_common_%"    : round(vc_pct.iloc[0] * 100, 1),
            "least_common"     : str(vc.index[-1]),
            "least_common_%"   : round(vc_pct.iloc[-1] * 100, 1),
            "n_rare_categories": n_rare,
            "chi2_p_vs_event"  : chi2_p,
            "flag_rare"        : n_rare > 0,
            "flag_imbalanced"  : vc_pct.iloc[0] > 0.90,
            "flag_assoc_event" : float(chi2_p) < 0.05 if not np.isnan(chi2_p) else False,
        })

    cat_df = pd.DataFrame(cat_rows)
    
    if verbose:
        print("=" * 60)
        print("STEP 4 - Univariate distribution analysis")
        print("=" * 60)
        print("Continuous features  : " + str(len(cont_df)))
        print("Categorical features : " + str(len(cat_df)))

        if not cont_df.empty:
            print("")
            print("Skewed (abs > " + str(skew_threshold) + ")      : " + str(cont_df["flag_skewed"].sum()))
            print("Non-normal (p<0.05)   : " + str(cont_df["flag_non_normal"].sum()))
            print("Has IQR outliers      : " + str(cont_df["flag_outliers"].sum()))
            print("Recommend log transf  : " + str(cont_df["recommend_log"].sum()))
            print("Corr TIME (p<0.05)    : " + str((cont_df["p_with_time"] < 0.05).sum()))
            print("Corr EVENT (p<0.05)   : " + str((cont_df["p_with_event"] < 0.05).sum()))

            print("")
            print("Top 10 by abs correlation with EVENT:")
            top = cont_df.dropna(subset=["r_with_event"]).copy()
            top["abs_r"] = top["r_with_event"].abs()
            top = top.nlargest(10, "abs_r")
            print(top[["feature", "r_with_event", "p_with_event",
                        "skewness", "n_outliers_iqr", "recommend_log"]].to_string(index=False))

            print("")
            print("Features recommended for log transformation:")
            log_recs = cont_df[cont_df["recommend_log"]]["feature"].tolist()
            if log_recs:
                for f in log_recs:
                    print("  " + f)
            else:
                print("  None")

        if not cat_df.empty:
            print("")
            print("Binary features              : " + str(cat_df["is_binary"].sum()))
            print("Features with rare categories: " + str(cat_df["flag_rare"].sum()))
            print("Highly imbalanced (>90%)     : " + str(cat_df["flag_imbalanced"].sum()))
            print("Associated with EVENT(p<0.05): " + str(cat_df["flag_assoc_event"].sum()))

            print("")
            print("Categorical features associated with EVENT:")
            assoc = cat_df[cat_df["flag_assoc_event"]][["feature", "n_categories", "chi2_p_vs_event"]]
            if not assoc.empty:
                print(assoc.to_string(index=False))
            else:
                print("  None significant at p < 0.05")

    return {"continuous": cont_df, "categorical": cat_df}

    if plot:

            if not cont_df.empty:

                skew_plot = cont_df.sort_values("skewness", key=abs, ascending=False).head(20)
                fig, ax = plt.subplots(figsize=(10, 5))
                bar_colors = skew_plot["skewness"].apply(
                    lambda x: "#E24B4A" if abs(x) > skew_threshold else "#1D9E75"
                )
                ax.barh(skew_plot["feature"], skew_plot["skewness"], color=bar_colors)
                ax.axvline(skew_threshold, color="#E24B4A", linestyle="--", linewidth=1)
                ax.axvline(-skew_threshold, color="#E24B4A", linestyle="--", linewidth=1)
                ax.set_xlabel("Skewness")
                ax.set_title("Step 4 - Skewness (top 20)")
                ax.invert_yaxis()
                plt.tight_layout()
                plt.show()

                event_plot = cont_df.dropna(subset=["r_with_event"]).copy()
                event_plot = event_plot.sort_values("r_with_event", key=abs, ascending=False).head(20)
                fig, ax = plt.subplots(figsize=(10, 5))
                bar_colors = event_plot["p_with_event"].apply(
                    lambda p: "#E24B4A" if p < 0.05 else "#378ADD"
                )
                ax.barh(event_plot["feature"], event_plot["r_with_event"], color=bar_colors)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Point-biserial r (feature vs EVENT)")
                ax.set_title("Step 4 - Correlation with LoA event (top 20)\nRed = p < 0.05")
                ax.invert_yaxis()
                plt.tight_layout()
                plt.show()

                time_plot = cont_df.dropna(subset=["r_with_time"]).copy()
                time_plot = time_plot.sort_values("r_with_time", key=abs, ascending=False).head(20)
                fig, ax = plt.subplots(figsize=(10, 5))
                bar_colors = time_plot["p_with_time"].apply(
                    lambda p: "#E24B4A" if p < 0.05 else "#378ADD"
                )
                ax.barh(time_plot["feature"], time_plot["r_with_time"], color=bar_colors)
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("Spearman r (feature vs TIME_IN_DAYS)")
                ax.set_title("Step 4 - Correlation with TIME_IN_DAYS (top 20)\nRed = p < 0.05")
                ax.invert_yaxis()
                plt.tight_layout()
                plt.show()

                out_plot = cont_df[cont_df["n_outliers_iqr"] > 0].sort_values(
                    "n_outliers_iqr", ascending=False).head(20)
                if not out_plot.empty:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.barh(out_plot["feature"], out_plot["n_outliers_iqr"], color="#EF9F27")
                    ax.set_xlabel("Number of outliers (IQR method)")
                    ax.set_title("Step 4 - IQR outlier counts (top 20)")
                    ax.invert_yaxis()
                    plt.tight_layout()
                    plt.show()

            if not cat_df.empty:

                chi_plot = cat_df.dropna(subset=["chi2_p_vs_event"]).sort_values("chi2_p_vs_event")
                if not chi_plot.empty:
                    fig, ax = plt.subplots(figsize=(10, max(4, len(chi_plot) * 0.3)))
                    bar_colors = chi_plot["chi2_p_vs_event"].apply(
                        lambda p: "#E24B4A" if p < 0.05 else "#378ADD"
                    )
                    ax.barh(chi_plot["feature"], chi_plot["chi2_p_vs_event"], color=bar_colors)
                    ax.axvline(0.05, color="#E24B4A", linestyle="--", linewidth=1, label="p = 0.05")
                    ax.set_xlabel("Chi-square p-value (vs EVENT)")
                    ax.set_title("Step 4 - Categorical association with LoA event\nRed = p < 0.05")
                    ax.legend(fontsize=9)
                    ax.invert_yaxis()
                    plt.tight_layout()
                    plt.show()
                    
                    
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def step5_survival_outcome(
    df,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    plot=True,
    verbose=True,
):
    if event_col not in df.columns or time_col not in df.columns:
        print("ERROR: time or event column not found in dataframe.")
        return {}

    T = pd.to_numeric(df[time_col], errors="coerce")

    e_raw = df[event_col]
    if e_raw.dtype == object:
        E = (
            e_raw.astype(str).str.strip()
            .map({"True": 1, "False": 0})
            .astype("float64")
        )
    else:
        E = e_raw.astype("float64")

    valid = T.notna() & E.notna()
    T = T[valid].reset_index(drop=True)
    E = E[valid].reset_index(drop=True)

    n_total = len(T)
    n_events = int(E.sum())
    n_censored = int((E == 0).sum())
    event_rate = round(E.mean() * 100, 1)
    censoring_rate = round((1 - E.mean()) * 100, 1)

    t_events = T[E == 1]
    t_censored = T[E == 0]

    summary = {
        "n_total"          : n_total,
        "n_events"         : n_events,
        "n_censored"       : n_censored,
        "event_rate_%"     : event_rate,
        "censoring_rate_%" : censoring_rate,
        "time_min"         : int(T.min()),
        "time_max"         : int(T.max()),
        "time_median"      : float(T.median()),
        "time_mean"        : round(float(T.mean()), 1),
        "time_std"         : round(float(T.std()), 1),
        "time_median_events"   : round(float(t_events.median()), 1) if n_events > 0 else np.nan,
        "time_median_censored" : round(float(t_censored.median()), 1) if n_censored > 0 else np.nan,
    }

    epv = round(n_events / max(1, len(df.columns) - 2), 2)
    summary["EPV"] = epv
    summary["max_safe_predictors"] = int(n_events // 10)
    
    kmf = KaplanMeierFitter()
    kmf.fit(T, E, label="Overall cohort")
    summary["median_survival_KM"] = kmf.median_survival_time_

    prob_1yr = float(kmf.survival_function_at_times([365]).values[0])
    prob_2yr = float(kmf.survival_function_at_times([730]).values[0])
    prob_5yr = float(kmf.survival_function_at_times([1825]).values[0])
    summary["prob_ambulatory_1yr"] = round(prob_1yr, 3)
    summary["prob_ambulatory_2yr"] = round(prob_2yr, 3)
    summary["prob_ambulatory_5yr"] = round(prob_5yr, 3)

    if verbose:
        print("=" * 60)
        print("STEP 5 - Survival outcome analysis")
        print("=" * 60)
        print("N total                  : " + str(n_total))
        print("N events (LoA)           : " + str(n_events) + "  (" + str(event_rate) + "%)")
        print("N censored               : " + str(n_censored) + "  (" + str(censoring_rate) + "%)")
        print("")
        print("TIME_IN_DAYS range       : " + str(summary["time_min"]) + " - " + str(summary["time_max"]))
        print("TIME_IN_DAYS median      : " + str(summary["time_median"]))
        print("TIME_IN_DAYS mean        : " + str(summary["time_mean"]))
        print("TIME_IN_DAYS std         : " + str(summary["time_std"]))
        print("")
        print("Median TIME events only  : " + str(summary["time_median_events"]))
        print("Median TIME censored only: " + str(summary["time_median_censored"]))
        print("")
        print("KM median survival (days): " + str(summary["median_survival_KM"]))
        print("P(ambulatory at 1yr)     : " + str(summary["prob_ambulatory_1yr"]))
        print("P(ambulatory at 2yr)     : " + str(summary["prob_ambulatory_2yr"]))
        print("P(ambulatory at 5yr)     : " + str(summary["prob_ambulatory_5yr"]))
        print("")
        print("Events per variable (EPV): " + str(epv))
        print("Max safe predictors      : " + str(summary["max_safe_predictors"]))
        if epv < 10:
            print("WARNING: EPV < 10 - high overfitting risk in CoxPH.")
            print("  EN-Cox regularisation is essential.")
        elif epv < 15:
            print("NOTE: EPV borderline - EN-Cox regularisation is appropriate.")
        else:
            print("OK: EPV adequate for regularised modelling.")
    
    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        kmf.plot_survival_function(ax=axes[0], ci_show=True, color="#1D9E75")
        axes[0].set_xlabel("Time (days)")
        axes[0].set_ylabel("P(remaining ambulatory)")
        axes[0].set_title("Step 5 - Overall KM curve (LoA endpoint)")
        axes[0].axvline(365, color="#EF9F27", linestyle="--", linewidth=1, label="1 year")
        axes[0].axvline(730, color="#378ADD", linestyle="--", linewidth=1, label="2 years")
        axes[0].legend(fontsize=9)

        axes[1].hist(
            T[E == 1].values, bins=20,
            alpha=0.7, color="#E24B4A", label="Event (LoA)"
        )
        axes[1].hist(
            T[E == 0].values, bins=20,
            alpha=0.6, color="#378ADD", label="Censored"
        )
        axes[1].set_xlabel("Time (days)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Step 5 - TIME_IN_DAYS distribution by outcome")
        axes[1].legend(fontsize=9)

        plt.tight_layout()
        plt.show()

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.boxplot(
            [T[E == 1].values, T[E == 0].values],
            labels=["Event (LoA)", "Censored"],
            patch_artist=True,
            boxprops=dict(facecolor="#E24B4A", alpha=0.6),
        )
        ax.set_ylabel("TIME_IN_DAYS")
        ax.set_title("Step 5 - TIME_IN_DAYS by outcome group")
        plt.tight_layout()
        plt.show()

    return summary

from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def step6_feature_outcome_association(
    df,
    continuous_cols,
    categorical_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    plot=True,
    verbose=True,
):
    if event_col not in df.columns or time_col not in df.columns:
        print("ERROR: time or event column not found in dataframe.")
        return {}

    e_raw = df[event_col]
    if e_raw.dtype == object:
        E = (
            e_raw.astype(str).str.strip()
            .map({"True": 1, "False": 0})
            .astype("float64")
        )
    else:
        E = e_raw.astype("float64")

    T = pd.to_numeric(df[time_col], errors="coerce")

    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    cont_rows = []
    for col in continuous_cols:
        sub = df[[col]].copy()
        sub[time_col] = T
        sub[event_col] = E
        sub = sub.dropna()

        if len(sub) < 20 or sub[col].nunique() < 3:
            continue

        try:
            sub[col] = sub[col].astype(float)
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(sub, duration_col=time_col, event_col=event_col, show_progress=False)
            row = cph.summary.loc[col]

            s_valid = sub[col]
            t_valid = sub[time_col]
            e_valid = sub[event_col]

            r_time, p_time = stats.spearmanr(s_valid.values, t_valid.values)
            r_event, p_event = stats.pointbiserialr(e_valid.values, s_valid.values)

            cont_rows.append({
                "feature"    : col,
                "n"          : len(sub),
                "HR"         : round(float(row["exp(coef)"]), 3),
                "HR_lower"   : round(float(row["exp(coef) lower 95%"]), 3),
                "HR_upper"   : round(float(row["exp(coef) upper 95%"]), 3),
                "p_cox"      : round(float(row["p"]), 4),
                "r_time"     : round(float(r_time), 3),
                "p_time"     : round(float(p_time), 4),
                "r_event"    : round(float(r_event), 3),
                "p_event"    : round(float(p_event), 4),
                "significant": float(row["p"]) < 0.05,
            })
        except Exception as e:
            pass

    cont_df = pd.DataFrame(cont_rows).sort_values("p_cox") if cont_rows else pd.DataFrame()
    
    cat_rows = []
    for col in categorical_cols:
        sub = df[[col]].copy()
        sub[time_col] = T
        sub[event_col] = E
        sub = sub.dropna()

        if len(sub) < 10 or sub[col].nunique() < 2:
            continue

        try:
            groups = sub[col].astype(str).unique()

            if len(groups) == 2:
                g0 = sub[sub[col].astype(str) == groups[0]]
                g1 = sub[sub[col].astype(str) == groups[1]]
                lr = logrank_test(
                    g0[time_col], g1[time_col],
                    g0[event_col], g1[event_col]
                )
                p_lr = float(lr.p_value)
            else:
                lr = multivariate_logrank_test(
                    sub[time_col],
                    sub[col].astype(str),
                    sub[event_col]
                )
                p_lr = float(lr.p_value)

            event_rate_per_group = (
                sub.groupby(sub[col].astype(str))[event_col]
                .agg(["sum", "count"])
                .rename(columns={"sum": "n_events", "count": "n_total"})
            )
            event_rate_per_group["event_%"] = round(
                event_rate_per_group["n_events"] / event_rate_per_group["n_total"] * 100, 1
            )

            cat_rows.append({
                "feature"      : col,
                "n"            : len(sub),
                "n_categories" : sub[col].nunique(),
                "p_logrank"    : round(p_lr, 4),
                "significant"  : p_lr < 0.05,
                "event_rate_by_group": event_rate_per_group["event_%"].to_dict(),
            })
        except Exception as e:
            pass

    cat_df = pd.DataFrame(cat_rows).sort_values("p_logrank") if cat_rows else pd.DataFrame()
    
    if verbose:
        print("=" * 60)
        print("STEP 6 - Feature outcome association")
        print("=" * 60)

        if not cont_df.empty:
            n_sig = cont_df["significant"].sum()
            print("Continuous features tested : " + str(len(cont_df)))
            print("Significant at p<0.05      : " + str(n_sig))
            print("")
            print("Top 15 continuous features by Cox p-value:")
            print(
                cont_df.head(15)[[
                    "feature", "HR", "HR_lower", "HR_upper", "p_cox",
                    "r_event", "p_event"
                ]].to_string(index=False)
            )

        if not cat_df.empty:
            n_sig_cat = cat_df["significant"].sum()
            print("")
            print("Categorical features tested: " + str(len(cat_df)))
            print("Significant at p<0.05      : " + str(n_sig_cat))
            print("")
            print("All categorical features by log-rank p-value:")
            print(
                cat_df[["feature", "n_categories", "p_logrank", "significant"]]
                .to_string(index=False)
            )
            print("")
            print("Event rates by group for significant categorical features:")
            for _, row in cat_df[cat_df["significant"]].iterrows():
                print("  " + str(row["feature"]) + ":")
                for grp, rate in row["event_rate_by_group"].items():
                    print("    " + str(grp) + " : " + str(rate) + "%")
                    
    if plot:

        if not cont_df.empty:
            top = cont_df.head(15).copy()
            fig, ax = plt.subplots(figsize=(8, 6))
            y_pos = list(range(len(top)))
            bar_colors = top["HR"].apply(
                lambda h: "#E24B4A" if h > 1 else "#1D9E75"
            )
            ax.barh(y_pos, top["HR"] - 1, left=1, color=bar_colors, alpha=0.8)
            ax.errorbar(
                top["HR"], y_pos,
                xerr=[top["HR"] - top["HR_lower"], top["HR_upper"] - top["HR"]],
                fmt="none", color="black", capsize=3, linewidth=1
            )
            ax.axvline(1, color="black", linewidth=0.8, linestyle="--")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top["feature"], fontsize=9)
            ax.set_xlabel("Hazard Ratio (univariate Cox)")
            ax.set_title("Step 6 - Univariate Cox HR (top 15 continuous features)")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

            r_plot = cont_df.dropna(subset=["r_event"]).copy()
            r_plot = r_plot.sort_values("r_event", key=abs, ascending=False).head(20)
            fig, ax = plt.subplots(figsize=(8, 6))
            bar_colors = r_plot["p_event"].apply(
                lambda p: "#E24B4A" if p < 0.05 else "#378ADD"
            )
            ax.barh(r_plot["feature"], r_plot["r_event"], color=bar_colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Point-biserial r (feature vs EVENT)")
            ax.set_title("Step 6 - Correlation with LoA event (top 20)\nRed = p < 0.05")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

        if not cat_df.empty:
            fig, ax = plt.subplots(figsize=(8, max(4, len(cat_df) * 0.35)))
            bar_colors = cat_df["p_logrank"].apply(
                lambda p: "#E24B4A" if p < 0.05 else "#378ADD"
            )
            ax.barh(cat_df["feature"], cat_df["p_logrank"], color=bar_colors)
            ax.axvline(0.05, color="#E24B4A", linestyle="--", linewidth=1, label="p = 0.05")
            ax.set_xlabel("Log-rank p-value")
            ax.set_title("Step 6 - Categorical features log-rank test\nRed = p < 0.05")
            ax.legend(fontsize=9)
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

    return {"continuous": cont_df, "categorical": cat_df}


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency


def step7_multicollinearity(
    df,
    continuous_cols,
    categorical_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    pearson_threshold=0.85,
    cramer_threshold=0.80,
    vif_threshold=10.0,
    plot=True,
    verbose=True,
):
    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    def cramers_v(x, y):
        x = x.astype(str)
        y = y.astype(str)
        ct = pd.crosstab(x, y)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            return np.nan
        chi2 = chi2_contingency(ct)[0]
        n = ct.values.sum()
        r, k = ct.shape
        denom = n * (min(r, k) - 1)
        if denom == 0:
            return np.nan
        return float(np.sqrt(chi2 / denom))

    flagged_cont = []
    corr_matrix = pd.DataFrame()

    if len(continuous_cols) >= 2:
        cont_data = df[continuous_cols].copy()
        for col in continuous_cols:
            cont_data[col] = pd.to_numeric(cont_data[col], errors="coerce")

        corr_matrix = cont_data.corr(method="spearman")

        for i in range(len(continuous_cols)):
            for j in range(i + 1, len(continuous_cols)):
                r = corr_matrix.iloc[i, j]
                if abs(r) >= pearson_threshold:
                    flagged_cont.append({
                        "feature_1"  : continuous_cols[i],
                        "feature_2"  : continuous_cols[j],
                        "spearman_r" : round(float(r), 3),
                        "abs_r"      : round(abs(float(r)), 3),
                    })

    flagged_cont_df = (
        pd.DataFrame(flagged_cont).sort_values("abs_r", ascending=False)
        if flagged_cont else pd.DataFrame()
    )
    
    flagged_cat = []
    cramer_matrix = pd.DataFrame()

    if len(categorical_cols) >= 2:
        cramer_vals = pd.DataFrame(
            index=categorical_cols,
            columns=categorical_cols,
            dtype=float
        )
        for i, c1 in enumerate(categorical_cols):
            for j, c2 in enumerate(categorical_cols):
                if i == j:
                    cramer_vals.loc[c1, c2] = 1.0
                elif i < j:
                    valid = df[[c1, c2]].dropna()
                    if len(valid) < 10:
                        cramer_vals.loc[c1, c2] = np.nan
                        cramer_vals.loc[c2, c1] = np.nan
                        continue
                    v = cramers_v(valid[c1], valid[c2])
                    cramer_vals.loc[c1, c2] = v
                    cramer_vals.loc[c2, c1] = v
                    if v is not None and not np.isnan(v) and v >= cramer_threshold:
                        flagged_cat.append({
                            "feature_1" : c1,
                            "feature_2" : c2,
                            "cramers_v" : round(v, 3),
                        })
        cramer_matrix = cramer_vals.astype(float)

    flagged_cat_df = (
        pd.DataFrame(flagged_cat).sort_values("cramers_v", ascending=False)
        if flagged_cat else pd.DataFrame()
    )

    vif_df = pd.DataFrame()
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        if len(continuous_cols) > 1:
            cont_data = df[continuous_cols].copy()
            for col in continuous_cols:
                cont_data[col] = pd.to_numeric(cont_data[col], errors="coerce")
            sub = cont_data.dropna()
            if len(sub) > len(continuous_cols):
                vif_rows = []
                for i, col in enumerate(continuous_cols):
                    try:
                        v = variance_inflation_factor(sub.values.astype(float), i)
                        vif_rows.append({"feature": col, "VIF": round(float(v), 2)})
                    except Exception:
                        pass
                vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    except ImportError:
        print("statsmodels not installed - VIF skipped.")
        
        
    if verbose:
        print("=" * 60)
        print("STEP 7 - Multicollinearity and correlation analysis")
        print("=" * 60)

        print("Continuous pairs |r| >= " + str(pearson_threshold) + " : " + str(len(flagged_cont_df)))
        if not flagged_cont_df.empty:
            print(flagged_cont_df[["feature_1", "feature_2", "spearman_r"]].to_string(index=False))

        print("")
        print("Categorical pairs V >= " + str(cramer_threshold) + "  : " + str(len(flagged_cat_df)))
        if not flagged_cat_df.empty:
            print(flagged_cat_df.to_string(index=False))

        if not vif_df.empty:
            print("")
            high_vif = vif_df[vif_df["VIF"] > vif_threshold]
            print("Features with VIF > " + str(vif_threshold) + " : " + str(len(high_vif)))
            if not high_vif.empty:
                print(high_vif.to_string(index=False))
            else:
                print("  None")

        print("")
        print("Clinical block guidance for correlated features:")
        print("  Motor tests (6MWD, 10MWR, 4SC, NSAA) are expected to correlate.")
        print("  Respiratory (FVC, FEV1, PCF) are expected to correlate.")
        print("  Do not drop features purely on r - review by clinical block.")
        print("  EN-Cox handles correlated features via L2 penalty.")
        print("  For RSF, correlated features split importance - acceptable for prediction.")

    if plot:

        if not corr_matrix.empty:
            fig, ax = plt.subplots(figsize=(
                max(8, len(continuous_cols) * 0.35),
                max(6, len(continuous_cols) * 0.3)
            ))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(
                corr_matrix,
                mask=mask,
                annot=len(continuous_cols) <= 20,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                vmin=-1,
                vmax=1,
                ax=ax,
                linewidths=0.3,
                annot_kws={"size": 7}
            )
            ax.set_title("Step 7 - Spearman correlation (continuous features)")
            plt.tight_layout()
            plt.show()

        if not flagged_cont_df.empty:
            top_pairs = flagged_cont_df.head(20).copy()
            labels = top_pairs["feature_1"] + " / " + top_pairs["feature_2"]
            fig, ax = plt.subplots(figsize=(9, max(4, len(top_pairs) * 0.35)))
            ax.barh(labels, top_pairs["spearman_r"].abs(), color="#E24B4A")
            ax.axvline(pearson_threshold, color="black", linestyle="--", linewidth=1,
                       label="Threshold (" + str(pearson_threshold) + ")")
            ax.set_xlabel("abs(Spearman r)")
            ax.set_title("Step 7 - Highly correlated continuous pairs")
            ax.legend(fontsize=9)
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

        if not cramer_matrix.empty and len(categorical_cols) >= 2:
            fig, ax = plt.subplots(figsize=(
                max(6, len(categorical_cols) * 0.5),
                max(5, len(categorical_cols) * 0.45)
            ))
            mask = np.triu(np.ones_like(cramer_matrix, dtype=bool))
            sns.heatmap(
                cramer_matrix,
                mask=mask,
                annot=len(categorical_cols) <= 15,
                fmt=".2f",
                cmap="Oranges",
                vmin=0,
                vmax=1,
                ax=ax,
                linewidths=0.3,
                annot_kws={"size": 7}
            )
            ax.set_title("Step 7 - Cramer V (categorical features)")
            plt.tight_layout()
            plt.show()

    return {
        "flagged_continuous" : flagged_cont_df,
        "flagged_categorical": flagged_cat_df,
        "vif"                : vif_df,
        "corr_matrix"        : corr_matrix,
        "cramer_matrix"      : cramer_matrix,
    }   

from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def step8_ph_assumption(
    df,
    continuous_cols,
    categorical_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    p_threshold=0.05,
    plot=True,
    verbose=True,
):
    if event_col not in df.columns or time_col not in df.columns:
        print("ERROR: time or event column not found in dataframe.")
        return pd.DataFrame()

    e_raw = df[event_col]
    if e_raw.dtype == object:
        E = (
            e_raw.astype(str).str.strip()
            .map({"True": 1, "False": 0})
            .astype("float64")
        )
    else:
        E = e_raw.astype("float64")

    T = pd.to_numeric(df[time_col], errors="coerce")

    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    all_cols = continuous_cols + categorical_cols
    rows = []

    for col in all_cols:
        sub = df[[col]].copy()
        sub[time_col] = T
        sub[event_col] = E
        sub = sub.dropna()

        if len(sub) < 20 or sub[col].nunique() < 2:
            continue

        try:
            if col in continuous_cols:
                sub[col] = sub[col].astype(float)
            else:
                sub[col] = sub[col].astype(str)
                dummies = pd.get_dummies(sub[col], drop_first=True, prefix=col)
                sub = pd.concat([sub[[time_col, event_col]], dummies], axis=1)
                dummy_cols = dummies.columns.tolist()

            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(sub, duration_col=time_col, event_col=event_col, show_progress=False)

            ph_result = proportional_hazard_test(cph, sub, time_transform="rank")
            ph_summary = ph_result.summary

            if col in continuous_cols:
                if col in ph_summary.index:
                    p = float(ph_summary.loc[col, "p"])
                    rows.append({
                        "feature"     : col,
                        "type"        : "continuous",
                        "p_schoenfeld": round(p, 4),
                        "PH_violated" : p < p_threshold,
                    })
            else:
                p_vals = []
                for dc in dummy_cols:
                    if dc in ph_summary.index:
                        p_vals.append(float(ph_summary.loc[dc, "p"]))
                if p_vals:
                    p_min = min(p_vals)
                    rows.append({
                        "feature"     : col,
                        "type"        : "categorical",
                        "p_schoenfeld": round(p_min, 4),
                        "PH_violated" : p_min < p_threshold,
                    })

        except Exception:
            pass

    result = (
        pd.DataFrame(rows)
        .sort_values("p_schoenfeld")
        .reset_index(drop=True)
    ) if rows else pd.DataFrame()

    return result


    if verbose:
        print("=" * 60)
        print("STEP 8 - Proportional hazards assumption check")
        print("=" * 60)

        if result.empty:
            print("No features could be tested.")
            return result

        n_tested = len(result)
        n_violated = int(result["PH_violated"].sum())
        n_cont_violated = int(result[result["type"] == "continuous"]["PH_violated"].sum())
        n_cat_violated = int(result[result["type"] == "categorical"]["PH_violated"].sum())

        print("Features tested          : " + str(n_tested))
        print("PH violated (p<" + str(p_threshold) + ")  : " + str(n_violated))
        print("  Continuous             : " + str(n_cont_violated))
        print("  Categorical            : " + str(n_cat_violated))

        if n_violated > 0:
            print("")
            print("Features violating PH assumption:")
            violated = result[result["PH_violated"]][["feature", "type", "p_schoenfeld"]]
            print(violated.to_string(index=False))
            print("")
            print("Interpretation for DMD LoA:")
            print("  PH violation means the HR of that feature changes over time.")
            print("  This is expected in DMD - hazard peaks between ages 9-13.")
            print("  Options:")
            print("  1. Stratify CoxPH on the violating feature.")
            print("  2. Add a time-varying interaction term.")
            print("  3. Use RSF or GBSA which do not assume PH.")
            print("  4. Report the violation and use EN-Cox with caution.")
        else:
            print("")
            print("No PH violations detected at p < " + str(p_threshold))
            print("Note: with n=219 this test has limited power.")
            print("Visual inspection of log-log KM plots is also recommended.")
            
    if plot and not result.empty:

        fig, ax = plt.subplots(figsize=(9, max(4, len(result) * 0.3)))
        bar_colors = result["p_schoenfeld"].apply(
            lambda p: "#E24B4A" if p < p_threshold else "#1D9E75"
        )
        ax.barh(result["feature"], result["p_schoenfeld"], color=bar_colors)
        ax.axvline(
            p_threshold, color="#E24B4A",
            linestyle="--", linewidth=1,
            label="p = " + str(p_threshold)
        )
        ax.set_xlabel("Schoenfeld residual p-value")
        ax.set_title(
            "Step 8 - Proportional hazards test\n"
            "Red = PH assumption violated (p < " + str(p_threshold) + ")"
        )
        ax.legend(fontsize=9)
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig("/mnt/user-data/outputs/step8_ph_test.png", dpi=150)
        plt.show()

        violated_features = result[result["PH_violated"]]["feature"].tolist()
        if violated_features:
            n_show = min(6, len(violated_features))
            fig, axes = plt.subplots(
                1, n_show,
                figsize=(4 * n_show, 4),
                squeeze=False
            )
            for idx, col in enumerate(violated_features[:n_show]):
                ax = axes[0][idx]
                if col not in df.columns:
                    continue
                try:
                    col_data = df[col].copy()
                    if col in continuous_cols:
                        median_val = col_data.median()
                        group = (col_data >= median_val).map(
                            {True: "above median", False: "below median"}
                        )
                    else:
                        group = col_data.astype(str)

                    valid = group.notna() & T.notna() & E.notna()
                    g = group[valid]
                    t_v = T[valid]
                    e_v = E[valid]

                    from lifelines import KaplanMeierFitter
                    for grp_name in g.unique():
                        mask = g == grp_name
                        kmf = KaplanMeierFitter()
                        kmf.fit(
                            t_v[mask], e_v[mask],
                            label=str(grp_name)
                        )
                        kmf.plot_survival_function(ax=ax, ci_show=False)

                    ax.set_title(col, fontsize=9)
                    ax.set_xlabel("Days")
                    ax.set_ylabel("P(ambulatory)")
                    ax.legend(fontsize=7)
                except Exception:
                    ax.set_title(col + " (error)", fontsize=9)

            plt.suptitle("Step 8 - KM curves for PH-violated features", fontsize=10)
            plt.tight_layout()
            plt.show()

    return result


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def step9_feature_filtering(
    df,
    missing_df,
    continuous_cols,
    categorical_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    drop_missing_threshold=30.0,
    rare_category_threshold=0.05,
    min_unique=2,
    verbose=True,
):
    continuous_cols = [c for c in continuous_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]
    all_feature_cols = continuous_cols + categorical_cols

    to_drop = []
    drop_reasons = {}

    # Rule 1: drop features above missing threshold
    if not missing_df.empty and "missing_%" in missing_df.columns:
        high_miss = missing_df[
            missing_df["missing_%"] >= drop_missing_threshold
        ]["feature"].tolist()
        high_miss = [f for f in high_miss if f in all_feature_cols]
        for f in high_miss:
            if f not in to_drop:
                to_drop.append(f)
                drop_reasons[f] = "missing > " + str(drop_missing_threshold) + "%"

    # Rule 2: drop zero or single unique value features
    for col in all_feature_cols:
        if col in to_drop:
            continue
        n_unique = df[col].nunique(dropna=True)
        if n_unique < min_unique:
            to_drop.append(col)
            drop_reasons[col] = "zero variance (" + str(n_unique) + " unique values)"

    # Rule 3: detect near-duplicate column names
    cols_norm = {}
    merge_candidates = []
    for col in all_feature_cols:
        norm = col.lower().replace(" ", "").replace("-", "").replace("_", "")
        if norm in cols_norm:
            merge_candidates.append({
                "feature_1": cols_norm[norm],
                "feature_2": col,
            })
        else:
            cols_norm[norm] = col

    merge_df = pd.DataFrame(merge_candidates) if merge_candidates else pd.DataFrame()

    # Rule 4: flag rare categories in categorical features
    rare_flags = []
    for col in categorical_cols:
        if col in to_drop:
            continue
        vc = df[col].value_counts(normalize=True)
        rare_cats = vc[vc < rare_category_threshold].index.tolist()
        if rare_cats:
            rare_flags.append({
                "feature"        : col,
                "rare_categories": str(rare_cats),
                "n_rare"         : len(rare_cats),
                "suggestion"     : "merge into other or drop if n < 5",
            })

    rare_df = pd.DataFrame(rare_flags) if rare_flags else pd.DataFrame()

    # Build keep list
    keep_continuous = [c for c in continuous_cols if c not in to_drop]
    keep_categorical = [c for c in categorical_cols if c not in to_drop]
    keep_all = keep_continuous + keep_categorical

    drop_df = pd.DataFrame([
        {"feature": f, "reason": drop_reasons.get(f, "unknown")}
        for f in to_drop
    ])
    
    if verbose:
        print("=" * 60)
        print("STEP 9 - Feature filtering decisions")
        print("=" * 60)
        print("Features before filtering : " + str(len(all_feature_cols)))
        print("  Continuous              : " + str(len(continuous_cols)))
        print("  Categorical             : " + str(len(categorical_cols)))
        print("")
        print("Features to DROP          : " + str(len(to_drop)))
        if not drop_df.empty:
            print(drop_df.to_string(index=False))

        print("")
        print("Features to KEEP          : " + str(len(keep_all)))
        print("  Continuous              : " + str(len(keep_continuous)))
        print("  Categorical             : " + str(len(keep_categorical)))

        print("")
        print("Merge candidates          : " + str(len(merge_df)))
        if not merge_df.empty:
            print(merge_df.to_string(index=False))
            print("  -> Review and merge manually before modelling.")

        print("")
        print("Features with rare categories : " + str(len(rare_df)))
        if not rare_df.empty:
            print(rare_df[["feature", "n_rare", "suggestion"]].to_string(index=False))

        print("")
        print("Next step: run step10 with keep_continuous and keep_categorical.")

    return {
        "drop"             : to_drop,
        "drop_df"          : drop_df,
        "keep_all"         : keep_all,
        "keep_continuous"  : keep_continuous,
        "keep_categorical" : keep_categorical,
        "merge_candidates" : merge_df,
        "rare_categories"  : rare_df,
    }


import numpy as np
import pandas as pd


def step10_imputation(
    df,
    missing_df,
    keep_continuous,
    keep_categorical,
    mnar_features,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    verbose=True,
):
    keep_all = keep_continuous + keep_categorical
    keep_all = [c for c in keep_all if c in df.columns]

    df_out = df[keep_all + [time_col, event_col]].copy()

    # Add missingness indicators for MNAR and high-missing features
    indicator_cols = []
    if not missing_df.empty and "action" in missing_df.columns:
        for _, row in missing_df.iterrows():
            col = row["feature"]
            if col not in keep_all:
                continue
            action = str(row.get("action", ""))
            if "indicator" not in action.lower():
                continue
            if df_out[col].isna().sum() == 0:
                continue
            ind_col = col + "__missing"
            df_out[ind_col] = df_out[col].isna().astype(int)
            indicator_cols.append(ind_col)

    # Also add indicators for any MNAR feature not already covered
    for col in mnar_features:
        if col not in keep_all:
            continue
        ind_col = col + "__missing"
        if ind_col in df_out.columns:
            continue
        if df_out[col].isna().sum() == 0:
            continue
        df_out[ind_col] = df_out[col].isna().astype(int)
        indicator_cols.append(ind_col)

    if verbose:
        print("=" * 60)
        print("STEP 10 - Imputation")
        print("=" * 60)
        print("Features kept            : " + str(len(keep_all)))
        print("  Continuous             : " + str(len(keep_continuous)))
        print("  Categorical            : " + str(len(keep_categorical)))
        print("Missingness indicators   : " + str(len(indicator_cols)))
        if indicator_cols:
            for ic in indicator_cols:
                print("  " + ic)
        remaining = df_out[keep_all].isna().sum().sum()
        print("Remaining missing values : " + str(remaining))
        print("")
        print("NOTE: This function adds missingness indicators only.")
        print("Actual imputation must be done inside CV folds.")

    return df_out, indicator_cols


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def step11_premodelling_summary(
    df,
    keep_continuous,
    keep_categorical,
    indicator_cols,
    time_col="TIME_IN_DAYS",
    event_col="EVENT",
    plot=True,
    verbose=True,
):
    keep_continuous = [c for c in keep_continuous if c in df.columns]
    keep_categorical = [c for c in keep_categorical if c in df.columns]
    indicator_cols = [c for c in indicator_cols if c in df.columns]

    all_features = keep_continuous + keep_categorical
    all_with_indicators = all_features + indicator_cols

    e_raw = df[event_col]
    if e_raw.dtype == object:
        E = (
            e_raw.astype(str).str.strip()
            .map({"True": 1, "False": 0})
            .astype("float64")
        )
    else:
        E = e_raw.astype("float64")

    T = pd.to_numeric(df[time_col], errors="coerce")

    n_patients = len(df)
    n_events = int(E.sum())
    n_censored = int((E == 0).sum())
    event_rate = round(E.mean() * 100, 1)
    censoring_rate = round((1 - E.mean()) * 100, 1)

    remaining_missing = int(df[all_features].isna().sum().sum())
    missing_per_col = df[all_features].isna().sum()
    cols_still_missing = missing_per_col[missing_per_col > 0]

    epv = round(n_events / max(len(all_with_indicators), 1), 2)
    max_predictors = int(n_events // 10)

    summary = {
        "n_patients"          : n_patients,
        "n_features_total"    : len(all_with_indicators),
        "n_continuous"        : len(keep_continuous),
        "n_categorical"       : len(keep_categorical),
        "n_indicators"        : len(indicator_cols),
        "n_events"            : n_events,
        "n_censored"          : n_censored,
        "event_rate_%"        : event_rate,
        "censoring_rate_%"    : censoring_rate,
        "remaining_missing"   : remaining_missing,
        "EPV"                 : epv,
        "max_safe_predictors" : max_predictors,
        "feature_cols"        : all_with_indicators,
        "continuous_cols"     : keep_continuous,
        "categorical_cols"    : keep_categorical,
        "indicator_cols"      : indicator_cols,
    }
    
    if verbose:
        print("=" * 60)
        print("STEP 11 - Pre-modelling dataset summary")
        print("=" * 60)
        print("Patients                 : " + str(n_patients))
        print("")
        print("Features breakdown:")
        print("  Continuous             : " + str(len(keep_continuous)))
        print("  Categorical            : " + str(len(keep_categorical)))
        print("  Missingness indicators : " + str(len(indicator_cols)))
        print("  Total                  : " + str(len(all_with_indicators)))
        print("")
        print("Outcome:")
        print("  Events (LoA)           : " + str(n_events) + " (" + str(event_rate) + "%)")
        print("  Censored               : " + str(n_censored) + " (" + str(censoring_rate) + "%)")
        print("")
        print("Remaining missing values : " + str(remaining_missing))
        if remaining_missing > 0:
            print("  Columns still missing (to be imputed inside CV):")
            for col, n in cols_still_missing.items():
                print("    " + col + " : " + str(n))
        else:
            print("  None - dataset is fully complete.")
        print("")
        print("Events per variable (EPV): " + str(epv))
        print("Max safe predictors      : " + str(max_predictors))

        if epv < 10:
            print("WARNING: EPV < 10.")
            print("  EN-Cox regularisation is essential.")
            print("  Consider reducing features further before CoxPH.")
        elif epv < 15:
            print("NOTE: EPV borderline.")
            print("  EN-Cox regularisation is appropriate.")
        else:
            print("OK: EPV adequate for regularised modelling.")

        print("")
        print("Dataset is ready for modelling pipeline.")
        print("")
        print("Suggested modelling order:")
        print("  1. Split into CV folds (recommended: 5-fold repeated 3x)")
        print("  2. Inside each fold: fit KNN or MICE imputer on train set")
        print("  3. Apply imputer to test fold")
        print("  4. Fit EN-Cox, RSF, ExtraST, GBSA on imputed train set")
        print("  5. Evaluate on imputed test fold using C-index and IBS")
        print("  6. Compare models across folds")
        
        
    if plot:

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Feature type breakdown
        type_counts = [
            len(keep_continuous),
            len(keep_categorical),
            len(indicator_cols),
        ]
        type_labels = ["Continuous", "Categorical", "Indicators"]
        type_colors = ["#1D9E75", "#378ADD", "#EF9F27"]
        bars = axes[0].bar(type_labels, type_counts, color=type_colors)
        for bar, count in zip(bars, type_counts):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                str(count),
                ha="center", fontsize=10
            )
        axes[0].set_title("Step 11 - Feature breakdown")
        axes[0].set_ylabel("Count")

        # Event vs censored pie
        axes[1].pie(
            [n_events, n_censored],
            labels=[
                "Event (LoA) " + str(event_rate) + "%",
                "Censored " + str(censoring_rate) + "%",
            ],
            colors=["#E24B4A", "#378ADD"],
            autopct="%1.0f%%",
            startangle=90,
        )
        axes[1].set_title("Step 11 - Event vs censored")

        # EPV gauge as horizontal bar
        epv_color = "#E24B4A" if epv < 10 else "#EF9F27" if epv < 15 else "#1D9E75"
        axes[2].barh(["EPV"], [epv], color=epv_color)
        axes[2].axvline(10, color="#E24B4A", linestyle="--", linewidth=1, label="min safe (10)")
        axes[2].axvline(15, color="#EF9F27", linestyle="--", linewidth=1, label="good (15)")
        axes[2].set_xlabel("Events per variable")
        axes[2].set_title("Step 11 - EPV")
        axes[2].legend(fontsize=8)
        axes[2].text(epv + 0.1, 0, str(epv), va="center", fontsize=10)

        plt.tight_layout()
        plt.show()

        # Missing values remaining per column
        if remaining_missing > 0:
            fig, ax = plt.subplots(figsize=(9, max(3, len(cols_still_missing) * 0.35)))
            ax.barh(cols_still_missing.index, cols_still_missing.values, color="#EF9F27")
            ax.set_xlabel("N missing")
            ax.set_title("Step 11 - Remaining missing values (to impute inside CV)")
            ax.invert_yaxis()
            plt.tight_layout()
            plt.show()

    return summary