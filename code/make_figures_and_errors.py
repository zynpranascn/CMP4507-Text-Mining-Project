import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, confusion_matrix

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
OUT_RUN_DIR = os.path.join(ROOT, "outputs", "clean_run_20261130")
FIG_DIR = os.path.join(OUT_RUN_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SEEDS = [13, 42, 2026]
CATEGORIES = ["Bug_Report", "Feature_Request", "General_Complaint"]

MODELS = [
    ("kmeans_k3", "K-Means (K=3)"),
    ("kmeans_k15", "K-Means (K=15)"),
    ("lda_k15", "LDA (K=15)"),
    ("bertopic_unsup", "SBERT+SVD+KMeans"),
    ("bertopic_guided", "Seed-guided SBERT+KMeans"),
]

plt.rcParams["font.sans-serif"] = "Calibri"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=CATEGORIES, zero_division=0))

if __name__ == "__main__":
    print("=== SECTION 3: GENERATING FIGURES AND ERROR ANALYSIS STRICTLY FROM outputs/clean_run_20261130/predictions.csv ===")
    pred_path = os.path.join(OUT_RUN_DIR, "predictions.csv")
    df = pd.read_csv(pred_path)
    y_true = df["label_auto"].values

    # -------------------------------------------------------------------------
    # 1. FIGURE 1: Main Macro-F1 Bar Chart with Mean ± Std Error Bars
    # -------------------------------------------------------------------------
    means = []
    stds = []
    labels = []
    for m_key, m_label in MODELS:
        scores = [macro_f1(y_true, df[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
        means.append(float(np.mean(scores)))
        stds.append(float(np.std(scores, ddof=1)))
        labels.append(m_label)

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=220)
    x = np.arange(len(MODELS))
    colors = ["#4a7ebb", "#2e75b6", "#5b9bd5", "#ed7d31", "#1f4e78"]
    bars = ax.bar(x, means, yerr=stds, capsize=6, width=0.52, color=colors, edgecolor="white",
                  error_kw={"elinewidth": 1.6, "ecolor": "#222222"})
    for b, m, s in zip(bars, means, stds):
        ax.annotate(f"{m:.4f}\n(±{s:.4f})", xy=(b.get_x() + b.get_width() / 2, m + s),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Test Macro-F1 (Mean ± Std across Seeds 13, 42, 2026)", fontsize=10, fontweight="bold")
    ax.set_title("Frozen Test Split (N = 5,400): Clustering Model Comparison (Mean ± Std)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_macro_f1_errorbars.png"))
    plt.close()

    # -------------------------------------------------------------------------
    # 2. FIGURE 2: label_source Breakdown Bar Chart (Mean ± Std Error Bars)
    # -------------------------------------------------------------------------
    sub_sources = [
        ("all", f"All (N={len(df)})", df),
        ("single_rule", f"single_rule (N={(df['label_source']=='single_rule').sum()})", df[df["label_source"] == "single_rule"]),
        ("multi_rule", f"multi_rule (N={(df['label_source']=='multi_rule').sum()})", df[df["label_source"] == "multi_rule"]),
        ("star_only", f"star_only (N={(df['label_source']=='star_only').sum()})", df[df["label_source"] == "star_only"]),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    width = 0.19
    src_colors = ["#1f4e78", "#2e75b6", "#ed7d31", "#a5a5a5"]

    for i, (s_key, s_label, sub_df) in enumerate(sub_sources):
        s_means = []
        s_stds = []
        yt_sub = sub_df["label_auto"].values
        for m_key, _ in MODELS:
            sc = [macro_f1(yt_sub, sub_df[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
            s_means.append(float(np.mean(sc)))
            s_stds.append(float(np.std(sc, ddof=1)))
        bars = ax.bar(x + (i - 1.5) * width, s_means, yerr=s_stds, capsize=3, width=width,
                      label=s_label, color=src_colors[i], edgecolor="white",
                      error_kw={"elinewidth": 1.0, "ecolor": "#222222"})
        for b, m in zip(bars, s_means):
            ax.annotate(f"{m:.2f}", xy=(b.get_x() + b.get_width() / 2, m),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Test Macro-F1 (Mean ± Std)", fontsize=10, fontweight="bold")
    ax.set_title("Test Macro-F1 Breakdown by Reference Label Source (all / single_rule / multi_rule / star_only)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="#f8f9fa", edgecolor="none", ncol=4, loc="upper left", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_label_source_breakdown.png"))
    plt.close()

    # -------------------------------------------------------------------------
    # 3. FIGURE 3: Per-Application Macro-F1 Heatmap (3-Seed Mean)
    # -------------------------------------------------------------------------
    apps = sorted(df["app"].unique())
    heat_mat = np.zeros((len(apps), len(MODELS)))
    for r_i, app in enumerate(apps):
        sub_app = df[df["app"] == app]
        yt_app = sub_app["label_auto"].values
        for c_i, (m_key, _) in enumerate(MODELS):
            sc = [macro_f1(yt_app, sub_app[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
            heat_mat[r_i, c_i] = float(np.mean(sc))

    heat_df = pd.DataFrame(heat_mat, index=apps, columns=labels)
    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=220)
    sns.heatmap(heat_df, annot=True, fmt=".3f", cmap="YlGnBu", cbar_kws={"label": "3-Seed Mean Macro-F1"}, ax=ax, linewidths=0.5)
    ax.set_title("Per-Application Test Performance (3-Seed Mean Macro-F1 on Frozen Test Split)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("Application (N = 600 Test Reviews per App)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Clustering Model", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_per_app_heatmap.png"))
    plt.close()

    # -------------------------------------------------------------------------
    # 4. ERROR ANALYSIS FOR GUIDED BERTOPIC (SEED 42)
    # -------------------------------------------------------------------------
    pred_col = "pred_bertopic_guided_seed42"
    y_pred = df[pred_col].values
    is_correct = (y_true == y_pred)
    n_wrong = int(np.sum(~is_correct))
    print(f"  Guided BERTopic (seed 42): Total Misclassified = {n_wrong} / {len(df)} ({n_wrong/len(df)*100:.2f}%)")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in CATEGORIES], columns=[f"Pred_{c}" for c in CATEGORIES])
    cm_df.to_csv(os.path.join(OUT_RUN_DIR, "guided_seed42_confusion_matrix.csv"))
    print("\n--- Guided BERTopic (Seed 42) Confusion Matrix ---")
    print(cm_df)

    # label_source x correct/wrong contingency table
    df_temp = df.copy()
    df_temp["outcome"] = np.where(is_correct, "Correct", "Wrong")
    ls_tab = pd.crosstab(df_temp["label_source"], df_temp["outcome"], margins=True)
    ls_tab["Error_Rate_Pct"] = np.round(ls_tab["Wrong"] / ls_tab["All"] * 100, 2)
    ls_tab.to_csv(os.path.join(OUT_RUN_DIR, "guided_seed42_label_source_accuracy.csv"))
    print("\n--- Guided BERTopic (Seed 42) label_source x Correct/Wrong ---")
    print(ls_tab)

    # 5 random misclassified examples per class pair (6 off-diagonal pairs x 5 = 30 rows, random_state=42)
    sampled_err_rows = []
    for true_c in CATEGORIES:
        for pred_c in CATEGORIES:
            if true_c == pred_c:
                continue
            pair_pool = df[(df["label_auto"] == true_c) & (df[pred_col] == pred_c)].copy()
            take = min(5, len(pair_pool))
            sampled_pair = pair_pool.sample(n=take, random_state=42)
            for _, r in sampled_pair.iterrows():
                sampled_err_rows.append({
                    "class_pair": f"{true_c} -> {pred_c}",
                    "id": r["id"],
                    "app": r["app"],
                    "label_auto": r["label_auto"],
                    "pred_seed_guided_sbert_kmeans_seed42": r[pred_col],
                    "label_source": r["label_source"],
                    "text": r["text"],
                    "error_reason": ""  # Strictly left blank for team to fill in
                })
    err_pair_df = pd.DataFrame(sampled_err_rows)
    err_pair_path = os.path.join(OUT_RUN_DIR, "error_samples_by_class_pair.csv")
    err_pair_df.to_csv(err_pair_path, index=False, encoding="utf-8")
    print(f"\n  Saved {len(err_pair_df)} misclassified examples (5 per class pair, blank error_reason) to {err_pair_path}")

    # Uber examples containing 'driver/friendly/safe/clean' and label_auto == Feature_Request
    uber_praise_regex = re.compile(r"\b(driver|friendly|safe|clean)\b", re.IGNORECASE)
    uber_feat_pool = df[
        (df["app"] == "Uber") &
        (df["label_auto"] == "Feature_Request") &
        (df["text"].apply(lambda t: bool(uber_praise_regex.search(str(t)))))
    ].copy()
    uber_out_df = uber_feat_pool[["id", "app", "label_auto", "label_source", pred_col, "text"]].copy()
    uber_out_path = os.path.join(OUT_RUN_DIR, "uber_driver_praise_as_feature_request.csv")
    uber_out_df.to_csv(uber_out_path, index=False, encoding="utf-8")
    print(f"  Found {len(uber_out_df)} Uber test examples matching 'driver/friendly/safe/clean' with label_auto=Feature_Request "
          f"(label_source breakdown: {uber_out_df['label_source'].value_counts().to_dict()}) -> saved to {uber_out_path}")
