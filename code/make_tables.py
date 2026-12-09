import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
RUN_ID = "clean_run_20261130"
OUT_RUN_DIR = os.path.join(ROOT, "outputs", RUN_ID)

SEEDS = [13, 42, 2026]
CATEGORIES = ["Bug_Report", "Feature_Request", "General_Complaint"]

MODELS = [
    ("kmeans_k3", "TF-IDF + K-Means (K=3)"),
    ("kmeans_k15", "TF-IDF + K-Means (K=15)"),
    ("lda_k15", "BoW + LDA (K=15)"),
    ("bertopic_unsup", "SBERT+SVD+KMeans"),
    ("bertopic_guided", "Seed-guided SBERT+KMeans"),
]

def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=CATEGORIES, zero_division=0))

def compute_mean_std(vals):
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return round(m, 4), round(s, 4), f"{m:.4f} ± {s:.4f}"

def paired_bootstrap_ci(df, model_a_key, model_b_key, n_boot=1000, seed=42):
    """
    Step 4(d): Paired bootstrap 95% confidence interval (1000 resamples) for
    Macro-F1 difference: Delta = MacroF1(model_b) - MacroF1(model_a).
    Evaluates across the 3 seeds (averaging the 3 seed Macro-F1s on each bootstrap resample).
    """
    rng = np.random.default_rng(seed)
    y_true = df["label_auto"].values
    n = len(df)

    preds_a = [df[f"pred_{model_a_key}_seed{s}"].values for s in SEEDS]
    preds_b = [df[f"pred_{model_b_key}_seed{s}"].values for s in SEEDS]

    # Point estimate across 3 seeds
    obs_a = np.mean([macro_f1(y_true, pa) for pa in preds_a])
    obs_b = np.mean([macro_f1(y_true, pb) for pb in preds_b])
    obs_diff = float(obs_b - obs_a)

    boot_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        fa = np.mean([macro_f1(yt_b, pa[idx]) for pa in preds_a])
        fb = np.mean([macro_f1(yt_b, pb[idx]) for pb in preds_b])
        boot_diffs[b] = fb - fa

    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    return {
        "comparison": f"{model_b_key} minus {model_a_key}",
        "model_a_mean_macro_f1": round(obs_a, 4),
        "model_b_mean_macro_f1": round(obs_b, 4),
        "observed_diff_b_minus_a": round(obs_diff, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "formatted_diff_95_ci": f"{obs_diff:+.4f} [{ci_low:+.4f}, {ci_high:+.4f}]",
        "n_bootstrap_samples": n_boot
    }

if __name__ == "__main__":
    print(f"=== STEP 4: GENERATING ALL TABLES STRICTLY FROM outputs/{RUN_ID}/predictions.csv ===")
    pred_path = os.path.join(OUT_RUN_DIR, "predictions.csv")
    val_pred_path = os.path.join(OUT_RUN_DIR, "val_predictions.csv")
    df_test = pd.read_csv(pred_path)
    df_val = pd.read_csv(val_pred_path)

    # -------------------------------------------------------------------------
    # TABLE (a): Overall Macro-F1 (mean ± std across 3 seeds) on Test & Val
    # -------------------------------------------------------------------------
    table_a_rows = []
    for m_key, m_name in MODELS:
        test_scores = [macro_f1(df_test["label_auto"].values, df_test[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
        val_scores = [macro_f1(df_val["label_auto"].values, df_val[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
        te_m, te_s, te_str = compute_mean_std(test_scores)
        va_m, va_s, va_str = compute_mean_std(val_scores)
        table_a_rows.append({
            "Model_Key": m_key,
            "Model_Name": m_name,
            "Test_Seed13": round(test_scores[0], 4),
            "Test_Seed42": round(test_scores[1], 4),
            "Test_Seed2026": round(test_scores[2], 4),
            "Test_Mean_Macro_F1": te_m,
            "Test_Std_Macro_F1": te_s,
            "Test_Macro_F1_Mean_Std": te_str,
            "Val_Mean_Macro_F1": va_m,
            "Val_Std_Macro_F1": va_s,
            "Val_Macro_F1_Mean_Std": va_str
        })
    df_table_a = pd.DataFrame(table_a_rows)
    df_table_a.to_csv(os.path.join(OUT_RUN_DIR, "table_a_macro_f1_summary.csv"), index=False)

    # Separate Supervised LR Reference Table (from lr_reference_predictions.csv, kept separate from clustering table)
    lr_path = os.path.join(OUT_RUN_DIR, "lr_reference_predictions.csv")
    lr_val_path = os.path.join(OUT_RUN_DIR, "lr_reference_val_predictions.csv")
    if os.path.exists(lr_path):
        df_lr_te = pd.read_csv(lr_path)
        df_lr_va = pd.read_csv(lr_val_path)
        lr_te_scores = [macro_f1(df_lr_te["label_auto"].values, df_lr_te[f"pred_lr_seed{s}"].values) for s in SEEDS]
        lr_va_scores = [macro_f1(df_lr_va["label_auto"].values, df_lr_va[f"pred_lr_seed{s}"].values) for s in SEEDS]
        lte_m, lte_s, lte_str = compute_mean_std(lr_te_scores)
        lva_m, lva_s, lva_str = compute_mean_std(lr_va_scores)
        df_lr_summary = pd.DataFrame([{
            "Model_Key": "supervised_lr_reference",
            "Model_Name": "Supervised Logistic Regression Reference (TF-IDF + Semantic Features)",
            "Test_Seed13": round(lr_te_scores[0], 4),
            "Test_Seed42": round(lr_te_scores[1], 4),
            "Test_Seed2026": round(lr_te_scores[2], 4),
            "Test_Mean_Macro_F1": lte_m,
            "Test_Std_Macro_F1": lte_s,
            "Test_Macro_F1_Mean_Std": lte_str,
            "Val_Macro_F1_Mean_Std": lva_str
        }])
        df_lr_summary.to_csv(os.path.join(OUT_RUN_DIR, "lr_supervised_reference_summary.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE (b): Macro-F1 by label_source (all / single_rule / multi_rule / star_only)
    # -------------------------------------------------------------------------
    subsets = [
        ("all", df_test),
        ("single_rule", df_test[df_test["label_source"] == "single_rule"]),
        ("multi_rule", df_test[df_test["label_source"] == "multi_rule"]),
        ("star_only", df_test[df_test["label_source"] == "star_only"]),
    ]
    table_b_rows = []
    for m_key, m_name in MODELS:
        row_b = {"Model_Key": m_key, "Model_Name": m_name}
        for sub_name, sub_df in subsets:
            scores = [macro_f1(sub_df["label_auto"].values, sub_df[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
            m, s, m_str = compute_mean_std(scores)
            row_b[f"{sub_name}_N"] = len(sub_df)
            row_b[f"{sub_name}_Mean"] = m
            row_b[f"{sub_name}_Std"] = s
            row_b[f"{sub_name}_Mean_Std"] = m_str
        table_b_rows.append(row_b)
    df_table_b = pd.DataFrame(table_b_rows)
    df_table_b.to_csv(os.path.join(OUT_RUN_DIR, "table_b_label_source_breakdown.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE (c): Per-Application Macro-F1 (mean ± std across 3 seeds)
    # -------------------------------------------------------------------------
    apps = sorted(df_test["app"].unique())
    table_c_rows = []
    for app in apps:
        sub_app = df_test[df_test["app"] == app]
        row_c = {"Application": app, "Test_N": len(sub_app)}
        for m_key, m_name in MODELS:
            scores = [macro_f1(sub_app["label_auto"].values, sub_app[f"pred_{m_key}_seed{s}"].values) for s in SEEDS]
            m, s, m_str = compute_mean_std(scores)
            row_c[f"{m_name}_Mean_Std"] = m_str
            row_c[f"{m_name}_Mean"] = m
        table_c_rows.append(row_c)
    df_table_c = pd.DataFrame(table_c_rows)
    df_table_c.to_csv(os.path.join(OUT_RUN_DIR, "table_c_per_app_macro_f1.csv"), index=False)

    # -------------------------------------------------------------------------
    # TABLE (d): Paired Bootstrap 95% CI (1000 resamples) for LDA vs. Unsupervised BERTopic
    # -------------------------------------------------------------------------
    print("Running Paired Bootstrap (1,000 resamples) for LDA vs. SBERT+SVD+KMeans...")
    ci_unsup_vs_lda = paired_bootstrap_ci(df_test, "lda_k15", "bertopic_unsup", n_boot=1000, seed=42)
    ci_unsup_vs_lda["comparison"] = "SBERT+SVD+KMeans minus BoW + LDA (K=15)"
    ci_guided_vs_lda = paired_bootstrap_ci(df_test, "lda_k15", "bertopic_guided", n_boot=1000, seed=42)
    ci_guided_vs_lda["comparison"] = "Seed-guided SBERT+KMeans minus BoW + LDA (K=15)"
    df_table_d = pd.DataFrame([ci_unsup_vs_lda, ci_guided_vs_lda])
    df_table_d.to_csv(os.path.join(OUT_RUN_DIR, "table_d_bootstrap_ci.csv"), index=False)

    print("\n--- TABLE (a): Overall Macro-F1 (Mean ± Std across Seeds 13, 42, 2026) ---")
    print(df_table_a[["Model_Name", "Test_Seed13", "Test_Seed42", "Test_Seed2026", "Test_Macro_F1_Mean_Std", "Val_Macro_F1_Mean_Std"]].to_string(index=False))

    if os.path.exists(lr_path):
        print("\n--- Separate Supervised LR Reference (Not in Clustering Table) ---")
        print(df_lr_summary[["Model_Name", "Test_Seed13", "Test_Seed42", "Test_Seed2026", "Test_Macro_F1_Mean_Std", "Val_Macro_F1_Mean_Std"]].to_string(index=False))

    print("\n--- TABLE (b): Macro-F1 by label_source (Test N=5,400) ---")
    print(df_table_b[["Model_Name", "all_Mean_Std", "single_rule_Mean_Std", "multi_rule_Mean_Std", "star_only_Mean_Std"]].to_string(index=False))

    print("\n--- TABLE (c): Per-Application Macro-F1 (Mean ± Std) ---")
    print(df_table_c[["Application"] + [f"{m_name}_Mean_Std" for _, m_name in MODELS]].to_string(index=False))

    print("\n--- TABLE (d): Paired Bootstrap 95% CI (1,000 Resamples) ---")
    print(df_table_d.to_string(index=False))
