import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

# Publication style settings
plt.rcParams.update({
    "font.family"       : "serif",
    "font.size"         : 11,
    "axes.titlesize"    : 12,
    "axes.labelsize"    : 11,
    "xtick.labelsize"   : 10,
    "ytick.labelsize"   : 10,
    "legend.fontsize"   : 9,
    "figure.dpi"        : 300,
    "savefig.dpi"       : 300,
    "savefig.bbox"      : "tight",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
    "grid.linestyle"    : "--",
})

MODEL_COLORS = {
    # Linear / statistical - Blues
    "coxph"       : "#1565C0",   # deep blue
    "weibull_aft" : "#5C9BD6",   # medium blue

    # Tree ensembles - Greens
    "rsf"         : "#2E7D32",   # deep green
    "xst"         : "#66BB6A",   # medium green

    # Gradient boosting - Oranges/Reds
    "gbsa"        : "#E65100",   # deep orange
    "c-gbsa"      : "#FF8A50",   # light orange
    "catboost"    : "#B71C1C",   # deep red

    # Baseline - Grey
    "km_baseline" : "#757575",   # medium grey
}

MODEL_MARKERS = {
    # Linear / statistical - circle and square
    "coxph"       : "o",    # circle
    "weibull_aft" : "s",    # square

    # Tree ensembles - triangle up and triangle down
    "rsf"         : "^",    # triangle up
    "xst"         : "v",    # triangle down

    # Gradient boosting - diamond, pentagon, star
    "gbsa"        : "D",    # diamond
    "c-gbsa"      : "P",    # plus filled
    "catboost"    : "*",    # star

    # Baseline - x
    "km_baseline" : "X",    # x filled
}

MODEL_LABELS = {
    "coxph"       : "EN-CoxPH",
    "weibull_aft" : "Weibull AFT",
    "rsf"         : "RSF",
    "xst"         : "ExtraST",
    "gbsa"        : "GBSA",
    "c-gbsa"      : "C-GBSA",
    "catboost"    : "CatBoost",
    "km_baseline" : "KM Baseline",
}

VERSION_LABELS = {
    "v1"  : "v1\nDemographics",
    "v2"  : "v2\n+History\n+Medication",
    "v3"  : "v3\n+NSAA",
    "v4"  : "v4\n+Functional\ntests",
    "v5"  : "v5\n+NSAA\n+Functional",
    "v6"  : "v6\n+Musc.",
    "v7"  : "v7\n+PUL",
    "v8"  : "v8\n+Respiratory",
    "v9"  : "v9\n+CVS",
    "v10" : "v10\nAll features",
}

SAVE_DIR = "figures"
os.makedirs(SAVE_DIR, exist_ok=True)

def load_version_results(results_base_dir):
    version_map = {
        "v1"  : "results-v1-demographics",
        "v2"  : "results-v2-demographics-dmd-history-medication",
        "v3"  : "results-v3-demographics-dmd-history-medication-nsaa",
        "v4"  : "results-v4-demographics-dmd-history-medication-ft",
        "v5"  : "results-v5-demographics-dmd-history-medication-nsaa-ft",
        "v6"  : "results-v6-musculoskeletal",
        "v7"  : "results-v7-pul",
        "v8"  : "results-v8-respiratory",
        "v9"  : "results-v9-cvs",
        "v10" : "results-v10-all-features",
    }

    # Metrics available in comparison_*.csv files
    metric_files = {
        "c_index"      : "comparison_c_index.csv",
        "c_index_ipcw" : "comparison_c_index_ipcw.csv",
        "mae"          : "comparison_mae.csv",
        "ibs"          : "comparison_ibs.csv",
        "f1"           : "comparison_f1.csv",
        "accuracy"     : "comparison_accuracy.csv",
    }

    all_versions = {}
    for version, folder in version_map.items():
        version_path = os.path.join(results_base_dir, folder)
        if not os.path.exists(version_path):
            print("Missing: " + version_path)
            continue

        # Load summary file for CI data
        summary_path = os.path.join(version_path, "final_results_summary.csv")
        summary_df = pd.DataFrame()
        if os.path.exists(summary_path):
            summary_df = pd.read_csv(summary_path)

        # Load each metric comparison file
        metric_data = {}
        for metric, fname in metric_files.items():
            fpath = os.path.join(version_path, fname)
            if os.path.exists(fpath):
                metric_data[metric] = pd.read_csv(fpath)

        if not metric_data:
            print("No metric files found for: " + version)
            continue

        # Build per-model results dict
        # Use c_index as the reference model list
        ref_df = metric_data.get("c_index", list(metric_data.values())[0])
        model_results = {}
        for _, row in ref_df.iterrows():
            model_name = str(row["model"]).strip()
            model_results[model_name] = {
                "metric_data"   : metric_data,
                "summary_df"    : summary_df,
                "model_name"    : model_name,
            }

        all_versions[version] = model_results
        print("Loaded " + version + ": " + str(len(model_results)) + " models - " + str(list(model_results.keys())))

    return all_versions


def get_metric_summary(version_results, metric="c_index"):
    rows = []
    for version, models in version_results.items():
        # All models share the same metric_data dict per version
        first_model = list(models.values())[0]
        metric_data = first_model["metric_data"]
        summary_df = first_model["summary_df"]

        if metric not in metric_data:
            continue

        df_metric = metric_data[metric]

        for _, row in df_metric.iterrows():
            model_name = str(row["model"]).strip()
            mean_val = float(row["mean"]) if "mean" in row and pd.notna(row["mean"]) else np.nan
            std_val = float(row["std"]) if "std" in row and pd.notna(row["std"]) else np.nan
            median_val = float(row["median"]) if "median" in row and pd.notna(row["median"]) else np.nan

            # Get CI from summary_df
            ci_lo, ci_hi = np.nan, np.nan
            if not summary_df.empty:
                lo_col = metric + "_ci_lo"
                hi_col = metric + "_ci_hi"
                model_row = summary_df[summary_df["model"] == model_name]
                if not model_row.empty:
                    if lo_col in model_row.columns:
                        ci_lo_val = model_row[lo_col].values[0]
                        ci_hi_val = model_row[hi_col].values[0]
                        if pd.notna(ci_lo_val):
                            ci_lo = float(ci_lo_val)
                            ci_hi = float(ci_hi_val)

            rows.append({
                "version" : version,
                "model"   : model_name,
                "mean"    : round(mean_val, 3) if not np.isnan(mean_val) else np.nan,
                "std"     : round(std_val, 3) if not np.isnan(std_val) else np.nan,
                "median"  : round(median_val, 3) if not np.isnan(median_val) else np.nan,
                "ci_lo"   : round(ci_lo, 3) if not np.isnan(ci_lo) else np.nan,
                "ci_hi"   : round(ci_hi, 3) if not np.isnan(ci_hi) else np.nan,
            })

    return pd.DataFrame(rows)

def figure3_incremental_performance(version_results, save_dir=SAVE_DIR):
    versions_ordered = [v for v in VERSION_LABELS if v in version_results]
    models_to_plot = [m for m in MODEL_LABELS if m != "km_baseline"]

    ci_summary = get_metric_summary(version_results, "c_index")
    mae_summary = get_metric_summary(version_results, "mae")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(versions_ordered))

    for ax, summary, metric_label, better in zip(
        axes,
        [ci_summary, mae_summary],
        ["C-index (higher is better)", "MAE in days (lower is better)"],
        ["high", "low"]
    ):
        for model_name in models_to_plot:
            model_data = summary[summary["model"] == model_name]
            means, stds = [], []
            for v in versions_ordered:
                row = model_data[model_data["version"] == v]
                if row.empty:
                    means.append(np.nan)
                    stds.append(np.nan)
                else:
                    means.append(float(row["mean"].values[0]))
                    stds.append(float(row["std"].values[0]))

            means = np.array(means, dtype=float)
            stds = np.array(stds, dtype=float)
            color = MODEL_COLORS.get(model_name, "#333333")
            label = MODEL_LABELS.get(model_name, model_name)

            # New
            marker = MODEL_MARKERS.get(model_name, "o")
            ax.plot(x, means, marker=marker, markersize=10,
                    color=color, label=label, linewidth=2,
                    zorder=3, markerfacecolor="white",
                    markeredgewidth=1.5, markeredgecolor=color)
            ax.fill_between(x, means - stds, means + stds,
                            alpha=0.12, color=color)

        # KM baseline as dashed reference
        km_data = summary[summary["model"] == "km_baseline"]
        km_means = []
        for v in versions_ordered:
            row = km_data[km_data["version"] == v]
            km_means.append(float(row["mean"].values[0]) if not row.empty else np.nan)
        ax.plot(x, km_means, linestyle="--", color="#999999",
                linewidth=1.2, label="KM Baseline", zorder=2)

        # Highlight v5
        v5_idx = versions_ordered.index("v5") if "v5" in versions_ordered else None
        if v5_idx is not None:
            ax.axvline(v5_idx, color="#D7191C", linestyle=":",
                       linewidth=1.2, alpha=0.7, zorder=1)
            ax.text(v5_idx + 0.1,
                    ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    "v5", color="#D7191C", fontsize=8, va="bottom")

        ax.set_xticks(x)
        ax.set_xticklabels(
            [VERSION_LABELS.get(v, v) for v in versions_ordered],
            fontsize=8, ha="center"
        )
        ax.set_xlabel("Feature set version", labelpad=8)
        ax.set_ylabel(metric_label)

    axes[0].set_title("A  Discrimination (C-index)", fontweight="bold", loc="left")
    axes[1].set_title("B  Time prediction error (MAE)", fontweight="bold", loc="left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.08))

    plt.suptitle(
        "Incremental contribution of feature domains to prediction performance",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    path = os.path.join(save_dir, "figure3_incremental_performance.pdf")
    plt.savefig(path, format="pdf")
    plt.savefig(path.replace(".pdf", ".png"), format="png")
    plt.show()
    print("Figure 3 saved: " + path)
    return fig

def figure2_km_curves(df, event_col="EVENT", time_col="TIME_IN_DAYS",
                      age_col="CURRENT_AGE", steroid_col=None,
                      mutation_col=None, save_dir=SAVE_DIR):
    E = df[event_col].astype(str).str.strip().map({"True": 1, "False": 0})
    T = pd.to_numeric(df[time_col], errors="coerce")

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    # Panel A - Overall KM
    ax = axes[0]
    kmf = KaplanMeierFitter()
    kmf.fit(T, E, label="Overall cohort (n=" + str(len(T)) + ")")
    kmf.plot_survival_function(ax=ax, ci_show=True,
                               color="#2166AC", linewidth=2)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Probability of remaining ambulatory")
    ax.set_title("A  Overall cohort", fontweight="bold", loc="left")
    ax.set_ylim(0, 1.05)
    med = kmf.median_survival_time_
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    if np.isfinite(med):
        med_str = "Median: " + str(int(med)) + "d"
    else:
        med_str = "Median: not reached"
    ax.text(0.98, 0.52, med_str,
            transform=ax.transAxes, ha="right", fontsize=8, color="gray")

    # Panel B - By age group
    ax = axes[1]
    age = pd.to_numeric(df[age_col], errors="coerce")
    age_groups = pd.cut(age, bins=[0, 8, 11, 99],
                        labels=["<8 yrs", "8-11 yrs", ">11 yrs"],
                        right=False)
    colors_age = ["#4DAC26", "#E66101", "#D7191C"]
    for grp, color in zip(["<8 yrs", "8-11 yrs", ">11 yrs"], colors_age):
        mask = age_groups == grp
        if mask.sum() < 5:
            continue
        kmf_g = KaplanMeierFitter()
        kmf_g.fit(T[mask], E[mask],
                  label=grp + " (n=" + str(mask.sum()) + ")")
        kmf_g.plot_survival_function(ax=ax, ci_show=False,
                                     color=color, linewidth=2)
    try:
        groups = age_groups.dropna().unique()
        if len(groups) >= 2:
            result = multivariate_logrank_test(T, age_groups, E)
            p = result.p_value
            p_str = "p<0.001" if p < 0.001 else "p=" + str(round(p, 3))
            ax.text(0.98, 0.98, p_str, transform=ax.transAxes,
                    ha="right", va="top", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="gray", alpha=0.8))
    except Exception:
        pass
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("")
    ax.set_title("B  By age group at baseline", fontweight="bold", loc="left")
    ax.set_ylim(0, 1.05)
    
    # Panel C - By steroid type
    ax = axes[2]
    if steroid_col and steroid_col in df.columns:
        steroid = df[steroid_col].astype(str).str.strip().str.lower()
        steroid_groups = steroid.replace({
            "none": "No steroids",
            "nan": "Unknown",
            "deflazacort": "Deflazacort",
            "prednisone": "Prednisone",
            "prednisolone": "Prednisone",
        })
        colors_ster = {"Deflazacort": "#2166AC",
                       "Prednisone": "#E66101",
                       "No steroids": "#999999",
                      "Unknown": "#999999",}
        for grp, color in colors_ster.items():
            mask = steroid_groups == grp
            if mask.sum() < 5:
                continue
            kmf_g = KaplanMeierFitter()
            kmf_g.fit(T[mask], E[mask],
                      label=grp + " (n=" + str(mask.sum()) + ")")
            kmf_g.plot_survival_function(ax=ax, ci_show=False,
                                         color=color, linewidth=2)
        try:
            result = multivariate_logrank_test(T, steroid_groups, E)
            p = result.p_value
            p_str = "p<0.001" if p < 0.001 else "p=" + str(round(p, 3))
            ax.text(0.98, 0.98, p_str, transform=ax.transAxes,
                    ha="right", va="top", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="gray", alpha=0.8))
        except Exception:
            pass
    else:
        ax.text(0.5, 0.5, "Steroid column\nnot provided",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="gray")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("")
    ax.set_title("C  By steroid type", fontweight="bold", loc="left")
    ax.set_ylim(0, 1.05)

    # Panel D - By mutation amenability
    ax = axes[3]
    if mutation_col and mutation_col in df.columns:
        mut = df[mutation_col].astype(str).str.strip()
        colors_mut = {"deletion": "#2166AC", "duplication": "#E66101",
                      "point_mutation": "#D7191C", "other": "#999999"}
        plotted = []
        for grp, color in colors_mut.items():
            mask = mut.str.lower() == grp.lower()
            if mask.sum() < 5:
                continue
            kmf_g = KaplanMeierFitter()
            label = grp.replace("_", " ").title() + " (n=" + str(mask.sum()) + ")"
            kmf_g.fit(T[mask], E[mask], label=label)
            kmf_g.plot_survival_function(ax=ax, ci_show=False,
                                         color=color, linewidth=2)
            plotted.append(grp)
        try:
            if len(plotted) >= 2:
                result = multivariate_logrank_test(T, mut, E)
                p = result.p_value
                p_str = "p<0.001" if p < 0.001 else "p=" + str(round(p, 3))
                ax.text(0.98, 0.98, p_str, transform=ax.transAxes,
                        ha="right", va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                  edgecolor="gray", alpha=0.8))
        except Exception:
            pass
    else:
        ax.text(0.5, 0.5, "Mutation column\nnot provided",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="gray")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("")
    ax.set_title("D  By mutation type", fontweight="bold", loc="left")
    ax.set_ylim(0, 1.05)

    for ax in axes:
        ax.legend(fontsize=8, frameon=True, loc="lower left")

    plt.suptitle(
        "Kaplan-Meier survival curves for loss of ambulation",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(save_dir, "figure2_km_curves.pdf")
    plt.savefig(path, format="pdf")
    plt.savefig(path.replace(".pdf", ".png"), format="png")
    plt.show()
    print("Figure 2 saved: " + path)
    return fig

def figure4_boxplots_v5(version_results, target_version="v5",
                        save_dir=SAVE_DIR):
    if target_version not in version_results:
        print("Version " + target_version + " not found.")
        return

    first_res = list(version_results[target_version].values())[0]
    metric_data = first_res["metric_data"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metric, ylabel, ascending in zip(
        axes,
        ["c_index", "mae"],
        ["C-index", "MAE (days)"],
        [False, True],
    ):
        if metric not in metric_data:
            ax.text(0.5, 0.5, metric + " not available",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        df_metric = metric_data[metric].copy()
        df_metric = df_metric.dropna(subset=["mean"])
        df_metric = df_metric.sort_values(
            "mean", ascending=ascending
        ).reset_index(drop=True)

        means   = df_metric["mean"].values.astype(float)
        stds    = df_metric["std"].values.astype(float)
        medians = df_metric["median"].values.astype(float) \
                  if "median" in df_metric.columns else means
        mins    = df_metric["min"].values.astype(float) \
                  if "min" in df_metric.columns else means - stds
        maxs    = df_metric["max"].values.astype(float) \
                  if "max" in df_metric.columns else means + stds

        labels = [MODEL_LABELS.get(str(m).strip(), str(m).strip())
                  for m in df_metric["model"].values]
        colors = [MODEL_COLORS.get(str(m).strip(), "#333333")
                  for m in df_metric["model"].values]

        x = np.arange(len(means))
        bar_width = 0.55

        # Bars (mean)
        ax.bar(x, means, width=bar_width,
               color=colors, alpha=0.78,
               edgecolor="white", linewidth=0.5, zorder=2)

        # Std error bars - no caps, thin line
        ax.errorbar(x, means, yerr=stds,
                    fmt="none", color="black",
                    linewidth=1.5, capsize=0, zorder=4,
                    label="+/- Std")

        # Min-max thin dashed lines
        for xi, lo, hi in zip(x, mins, maxs):
            ax.plot([xi, xi], [lo, hi], color="#555555",
                    linewidth=0.8, linestyle="--",
                    alpha=0.6, zorder=3)

        # New - use model-specific marker for median point
        for xi, med_val, model_name in zip(
            x, medians,
            [str(m).strip() for m in df_metric["model"].values]
        ):
            marker = MODEL_MARKERS.get(model_name, "o")
            ax.scatter(xi, med_val, color="white",
                       edgecolors="black", zorder=7,
                       s=50, marker=marker, linewidths=1.5)
            
        # Value annotations - placed below the bar top to avoid overlap
        for xi, mean_val, std_val, max_val in zip(x, means, stds, maxs):
            offset = (maxs.max() - means.min()) * 0.03
            ax.text(xi, max_val + offset,
                    str(round(mean_val, 3)),
                    ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="black")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(ylabel)

        # Y axis limits with padding for annotations
        y_pad = (maxs.max() - means.min()) * 0.18
        if metric == "c_index":
            ax.set_ylim(
                max(0, float(mins.min()) - 0.05),
                min(1.08, float(maxs.max()) + y_pad)
            )
        else:
            ax.set_ylim(
                max(0, float(mins.min()) - 30),
                float(maxs.max()) + y_pad + 30
            )

        # Legend showing std bars, median, and min-max range
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color="black", linewidth=1.5,
                   label="+/- Std (error bar)"),
            # In the legend_elements list, replace the median entry with:
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="white", markeredgecolor="black",
                   markersize=7, label="Median (model marker)",
                   linewidth=0),
            Line2D([0], [0], marker="D", color="w",
                   markerfacecolor="white", markeredgecolor="black",
                   markersize=7, label="Median", linewidth=0),
        ]
        ax.legend(handles=legend_elements, fontsize=8,
                  loc="upper right", frameon=True)

    axes[0].set_title("A  C-index at feature set " + target_version,
                       fontweight="bold", loc="left")
    axes[1].set_title("B  MAE (days) at feature set " + target_version,
                       fontweight="bold", loc="left")

    plt.suptitle(
        "Model performance at optimal feature set (" + target_version +
        ": demographics + DMD history + medication + NSAA + functional tests)",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(save_dir, "figure4_boxplots_" + target_version + ".pdf")
    plt.savefig(path, format="pdf")
    plt.savefig(path.replace(".pdf", ".png"), format="png")
    plt.show()
    print("Figure 4 saved: " + path)
    return fig


def figure5_sensitivity_f1(version_results, target_version="v5",
                            best_model=None, results_base_dir=".",
                            save_dir=SAVE_DIR):
    if target_version not in version_results:
        print("Version " + target_version + " not found.")
        return

    # Load prediction arrays from CSVs
    models = version_results[target_version]

    if best_model is None:
        best_c, best_model = -1, None
        for m, res in models.items():
            fold_df = res["fold_metrics"]
            if "c_index" in fold_df.columns:
                mean_ci = fold_df["c_index"].dropna().mean()
                if mean_ci > best_c:
                    best_c = mean_ci
                    best_model = m

    print("Generating Figure 5 for: " + str(best_model))

    # Load curves CSV if already saved
    curves_path = os.path.join(
        "results-" + target_version + "-demographics-dmd-history-medication-nsaa-ft",
        best_model, "curves_with_ci.csv"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    days = [0, 90, 180, 270, 360, 540, 720, 900, 1080, 1260]

    if os.path.exists(curves_path):
        curves_df = pd.read_csv(curves_path)
        sens = curves_df["sensitivity"].values
        sens_lo = curves_df["sensitivity_lo"].values
        sens_hi = curves_df["sensitivity_hi"].values
        f1 = curves_df["f1"].values
        f1_lo = curves_df["f1_lo"].values
        f1_hi = curves_df["f1_hi"].values
        days_plot = curves_df["days"].values
    else:
        print("Curves CSV not found at: " + curves_path)
        print("Returning empty figure.")
        return fig

    color = MODEL_COLORS.get(best_model, "#2166AC")
    label = MODEL_LABELS.get(best_model, best_model)

    axes[0].plot(days_plot, sens, color=color, linewidth=2.5, label=label)
    axes[0].fill_between(days_plot, sens_lo, sens_hi,
                         alpha=0.2, color=color, label="95% bootstrap CI")
    axes[0].set_xlabel("Day tolerance")
    axes[0].set_ylabel("Sensitivity")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("A  Sensitivity over day tolerance",
                       fontweight="bold", loc="left")
    axes[0].legend(fontsize=9)

    axes[1].plot(days_plot, f1, color=color, linewidth=2.5, label=label)
    axes[1].fill_between(days_plot, f1_lo, f1_hi,
                         alpha=0.2, color=color, label="95% bootstrap CI")
    axes[1].set_xlabel("Day tolerance")
    axes[1].set_ylabel("F1-score")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("B  F1-score over day tolerance",
                       fontweight="bold", loc="left")
    axes[1].legend(fontsize=9)

    plt.suptitle(
        "Task 2 time prediction performance - " + label + " at feature set v5",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(save_dir, "figure5_sensitivity_f1.pdf")
    plt.savefig(path, format="pdf")
    plt.savefig(path.replace(".pdf", ".png"), format="png")
    plt.show()
    print("Figure 5 saved: " + path)
    return fig


def generate_performance_tables(version_results,
                                target_versions=("v5", "v10"),
                                save_dir=SAVE_DIR):
    for target_version in target_versions:
        if target_version not in version_results:
            print("Version " + target_version + " not found - skipping table.")
            continue

        models = version_results[target_version]
        model_order = [m for m in MODEL_LABELS if m in models]
        rows = []

        for model_name in model_order:
            res = models[model_name]
            fold_df = res["fold_metrics"]
            boot_df = res["fold_bootstrap"]
            row = {"Model": MODEL_LABELS.get(model_name, model_name)}

            for metric, label in [
                ("c_index", "C-index"),
                ("mae", "MAE (days)"),
                ("f1", "F1"),
                ("accuracy", "Accuracy"),
            ]:
                if metric in fold_df.columns:
                    vals = fold_df[metric].dropna()
                    if len(vals) > 0:
                        mean_val = round(float(vals.mean()), 3)
                        std_val = round(float(vals.std()), 3)

                        lo_col = metric + "_lo"
                        hi_col = metric + "_hi"
                        if (not boot_df.empty and
                                lo_col in boot_df.columns and
                                boot_df[lo_col].dropna().shape[0] > 0):
                            lo = round(float(boot_df[lo_col].dropna().mean()), 3)
                            hi = round(float(boot_df[hi_col].dropna().mean()), 3)
                            ci_str = " [" + str(lo) + "-" + str(hi) + "]"
                        else:
                            ci_str = ""

                        row[label] = (str(mean_val) + " +/- " +
                                      str(std_val) + ci_str)
                    else:
                        row[label] = "N/A"
                else:
                    row[label] = "N/A"

            rows.append(row)

        table_df = pd.DataFrame(rows)
        csv_path = os.path.join(
            save_dir, "table2_performance_" + target_version + ".csv"
        )
        table_df.to_csv(csv_path, index=False)
        print("")
        print("Performance table - " + target_version)
        print(table_df.to_string(index=False))
        print("Saved: " + csv_path)

    return table_df


def generate_incremental_table(version_results, save_dir=SAVE_DIR):
    versions_ordered = [v for v in VERSION_LABELS if v in version_results]
    ci_summary = get_metric_summary(version_results, "c_index")
    mae_summary = get_metric_summary(version_results, "mae")

    rows = []
    for version in versions_ordered:
        for model_name in MODEL_LABELS:
            ci_row = ci_summary[
                (ci_summary["version"] == version) &
                (ci_summary["model"] == model_name)
            ]
            mae_row = mae_summary[
                (mae_summary["version"] == version) &
                (mae_summary["model"] == model_name)
            ]
            if ci_row.empty:
                continue
            rows.append({
                "Version"  : version,
                "Model"    : MODEL_LABELS.get(model_name, model_name),
                "C-index"  : str(round(float(ci_row["mean"].values[0]), 3)) +
                             " +/- " +
                             str(round(float(ci_row["std"].values[0]), 3)),
                "MAE"      : str(round(float(mae_row["mean"].values[0]), 1)) +
                             " +/- " +
                             str(round(float(mae_row["std"].values[0]), 1))
                             if not mae_row.empty else "N/A",
            })

    table_df = pd.DataFrame(rows)
    csv_path = os.path.join(save_dir, "supplementary_table_incremental.csv")
    table_df.to_csv(csv_path, index=False)
    print("Supplementary incremental table saved: " + csv_path)
    return table_df

def run_all_figures(df, results_base_dir,
                    steroid_col=None, mutation_col=None,
                    target_version="v5", save_dir=SAVE_DIR):

    os.makedirs(save_dir, exist_ok=True)

    print("Loading version results from: " + results_base_dir)
    version_results = load_version_results(results_base_dir)
    print("Versions loaded: " + str(list(version_results.keys())))
    print("")

    # Identify best model at target version
    best_model, best_c = None, -1
    if target_version in version_results:
        for m, res in version_results[target_version].items():
            fold_df = res["fold_metrics"]
            if "c_index" in fold_df.columns:
                mean_ci = fold_df["c_index"].dropna().mean()
                if mean_ci > best_c:
                    best_c = mean_ci
                    best_model = m
    print("Best model at " + target_version + ": " +
          str(best_model) + " (C-index=" + str(round(best_c, 3)) + ")")
    print("")

    print("Generating Figure 2 - KM curves ...")
    try:
        figure2_km_curves(
            df, steroid_col=steroid_col,
            mutation_col=mutation_col, save_dir=save_dir
        )
    except Exception as e:
        print("Figure 2 failed: " + str(e))

    print("")
    print("Generating Figure 3 - Incremental performance ...")
    try:
        figure3_incremental_performance(version_results, save_dir=save_dir)
    except Exception as e:
        print("Figure 3 failed: " + str(e))

    print("")
    print("Generating Figure 4 - Box plots at " + target_version + " ...")
    try:
        figure4_boxplots_v5(version_results,
                            target_version=target_version, save_dir=save_dir)
    except Exception as e:
        print("Figure 4 failed: " + str(e))

    print("")
    print("Generating Figure 5 - Sensitivity and F1 curves ...")
    try:
        figure5_sensitivity_f1(
            version_results, target_version=target_version,
            best_model=best_model, save_dir=save_dir
        )
    except Exception as e:
        print("Figure 5 failed: " + str(e))

    print("")
    print("Generating performance tables ...")
    try:
        generate_performance_tables(
            version_results, target_versions=(target_version, "v10"),
            save_dir=save_dir
        )
        generate_incremental_table(version_results, save_dir=save_dir)
    except Exception as e:
        print("Tables failed: " + str(e))

    print("")
    print("All figures and tables saved to: " + save_dir)
    return version_results, best_model
