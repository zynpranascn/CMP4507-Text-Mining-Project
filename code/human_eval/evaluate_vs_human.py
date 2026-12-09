import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

HUMAN_DIR = os.path.dirname(os.path.abspath(__file__))
CATEGORIES_3 = ["Bug_Report", "Feature_Request", "General_Complaint"]
ALL_LABELS_4 = ["Bug_Report", "Feature_Request", "General_Complaint", "Out_of_scope"]
SEEDS = [13, 42, 2026]

MODELS = [
    ("kmeans_k3", "TF-IDF + K-Means (K=3)"),
    ("kmeans_k15", "TF-IDF + K-Means (K=15)"),
    ("lda_k15", "BoW + LDA (K=15)"),
    ("bertopic_unsup", "SBERT+SVD+KMeans"),
    ("bertopic_guided", "Seed-guided SBERT+KMeans"),
    ("lr", "Supervised Logistic Regression Reference"),
]

def load_final_human_labels():
    """
    Combines agreed labels from merged_pair_annotations.csv and resolved labels from disagreements.csv.
    """
    merged_path = os.path.join(HUMAN_DIR, "merged_pair_annotations.csv")
    dis_path = os.path.join(HUMAN_DIR, "disagreements.csv")
    if not os.path.exists(merged_path):
        raise FileNotFoundError("Run human_eval/agreement.py first to produce merged_pair_annotations.csv!")

    pairs_df = pd.read_csv(merged_path)
    adjudicated_map = {}
    if os.path.exists(dis_path):
        dis_df = pd.read_csv(dis_path)
        for _, r in dis_df.iterrows():
            adj = str(r.get("adjudicated_label", "")).strip()
            if not adj or adj == "nan":
                raise ValueError(f"Unresolved disagreement for {r['item_id']} in disagreements.csv! Fill 'adjudicated_label'.")
            adjudicated_map[r["item_id"]] = adj

    final_rows = []
    for _, r in pairs_df.iterrows():
        iid = r["item_id"]
        if r["agree"]:
            h_primary = str(r["label_1"]).strip()
        else:
            h_primary = adjudicated_map[iid]

        is_multi = (str(r.get("multi_1", "")).strip() == "Evet") or (str(r.get("multi_2", "")).strip() == "Evet")
        sec_candidates = [str(r.get("sec_1", "")).strip(), str(r.get("sec_2", "")).strip()]
        sec_valid = [s for s in sec_candidates if s in CATEGORIES_3 and s != h_primary]
        h_secondary = sec_valid[0] if sec_valid else ""

        final_rows.append({
            "item_id": iid,
            "human_primary": h_primary,
            "human_multi_intent": "Evet" if is_multi else "Hayır",
            "human_secondary": h_secondary
        })
    return pd.DataFrame(final_rows)

def apply_flexible_target(y_primary, y_secondary, multi_flags, y_pred):
    """
    Flexible evaluation mode: if multi_intent == 'Evet' and model prediction matches human_secondary,
    treat the effective ground-truth label for that instance as human_secondary.
    """
    y_eff = list(y_primary)
    for i in range(len(y_eff)):
        if multi_flags[i] == "Evet" and y_secondary[i] in CATEGORIES_3:
            if y_pred[i] == y_secondary[i]:
                y_eff[i] = y_secondary[i]
    return np.array(y_eff)

def bootstrap_metric(df_eval, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(df_eval)
    obs = float(metric_fn(df_eval))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(metric_fn(df_eval.iloc[idx]))
    ci_low = float(np.percentile(boots, 2.5))
    ci_high = float(np.percentile(boots, 97.5))
    return {
        "estimate": round(obs, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "formatted": f"{obs:.4f} [{ci_low:.4f}, {ci_high:.4f}]"
    }

if __name__ == "__main__":
    print("=== EVALUATING MODELS AND AUTO-LABELS AGAINST FINAL HUMAN ANNOTATIONS ===")
    human_df = load_final_human_labels()
    key_df = pd.read_csv(os.path.join(HUMAN_DIR, "_KEY_DO_NOT_OPEN.csv"))
    key_main = key_df[key_df["set_type"] == "main_200"].copy()
    df = key_main.merge(human_df, on="item_id", how="inner")

    results = {}

    # (a) Agreement of label_auto with human_primary (overall and by label_source)
    def auto_acc_fn(d):
        return accuracy_score(d["human_primary"], d["label_auto"])

    def auto_f1_fn(d):
        return f1_score(d["human_primary"], d["label_auto"], average="macro", labels=CATEGORIES_3, zero_division=0)

    results["a_label_auto_vs_human"] = {
        "overall_N": len(df),
        "overall_accuracy": bootstrap_metric(df, auto_acc_fn),
        "overall_macro_f1_3class": bootstrap_metric(df, auto_f1_fn),
        "by_label_source": {}
    }
    for src, grp in df.groupby("label_source"):
        results["a_label_auto_vs_human"]["by_label_source"][src] = {
            "N": len(grp),
            "accuracy": bootstrap_metric(grp, auto_acc_fn),
            "macro_f1_3class": bootstrap_metric(grp, auto_f1_fn)
        }

    # (b) Out_of_scope and multi_intent rate by label_source and by app
    oos_fn = lambda d: np.mean(d["human_primary"] == "Out_of_scope")
    mi_fn = lambda d: np.mean(d["human_multi_intent"] == "Evet")

    results["b_out_of_scope_and_multi_intent_rates"] = {
        "overall_out_of_scope_rate": bootstrap_metric(df, oos_fn),
        "overall_multi_intent_rate": bootstrap_metric(df, mi_fn),
        "by_label_source": {
            src: {
                "N": len(grp),
                "out_of_scope_rate": bootstrap_metric(grp, oos_fn),
                "multi_intent_rate": bootstrap_metric(grp, mi_fn)
            } for src, grp in df.groupby("label_source")
        },
        "by_app": {
            app: {
                "N": len(grp),
                "out_of_scope_rate": round(float(oos_fn(grp)), 4),
                "multi_intent_rate": round(float(mi_fn(grp)), 4)
            } for app, grp in df.groupby("app")
        }
    }

    # (c) & (d) 5 Clustering Models + LR: Accuracy & Macro-F1 (Strict vs Flexible) x (Out_of_scope Included vs Excluded) with Bootstrap 95% CI
    df_in_scope = df[df["human_primary"] != "Out_of_scope"].copy()
    model_eval_rows = []

    for m_key, m_name in MODELS:
        for scope_label, sub_d in [("Out_of_scope_Included", df), ("Out_of_scope_Excluded", df_in_scope)]:
            for mode_label in ["Strict_Primary", "Flexible_MultiIntent"]:
                def acc_3seed(d, mk=m_key, ml=mode_label):
                    accs = []
                    for s in SEEDS:
                        yp = d[f"pred_{mk}_seed{s}"].values
                        yt = d["human_primary"].values
                        if ml == "Flexible_MultiIntent":
                            yt = apply_flexible_target(yt, d["human_secondary"].values, d["human_multi_intent"].values, yp)
                        accs.append(accuracy_score(yt, yp))
                    return np.mean(accs)

                def f1_3seed(d, mk=m_key, ml=mode_label):
                    f1s = []
                    for s in SEEDS:
                        yp = d[f"pred_{mk}_seed{s}"].values
                        yt = d["human_primary"].values
                        if ml == "Flexible_MultiIntent":
                            yt = apply_flexible_target(yt, d["human_secondary"].values, d["human_multi_intent"].values, yp)
                        f1s.append(f1_score(yt, yp, average="macro", labels=CATEGORIES_3, zero_division=0))
                    return np.mean(f1s)

                acc_boot = bootstrap_metric(sub_d, acc_3seed)
                f1_boot = bootstrap_metric(sub_d, f1_3seed)
                model_eval_rows.append({
                    "Model_Key": m_key,
                    "Model_Name": m_name,
                    "Scope": scope_label,
                    "N": len(sub_d),
                    "Evaluation_Mode": mode_label,
                    "Accuracy_95_CI": acc_boot["formatted"],
                    "Macro_F1_95_CI": f1_boot["formatted"],
                    "Accuracy_Point": acc_boot["estimate"],
                    "Macro_F1_Point": f1_boot["estimate"]
                })

    eval_table_df = pd.DataFrame(model_eval_rows)
    eval_table_df.to_csv(os.path.join(HUMAN_DIR, "models_vs_human_results.csv"), index=False, encoding="utf-8")
    results["c_d_models_vs_human"] = model_eval_rows

    with open(os.path.join(HUMAN_DIR, "evaluate_vs_human_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Saved human evaluation comparison to human_eval/models_vs_human_results.csv and evaluate_vs_human_report.json")
    print(eval_table_df[["Model_Name", "Scope", "Evaluation_Mode", "Accuracy_95_CI", "Macro_F1_95_CI"]].to_string(index=False))
