import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HUMAN_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_LABELS = ["Bug_Report", "Feature_Request", "General_Complaint", "Out_of_scope"]

ADJUDICATOR_MAP = {
    "AB": "C",
    "CD": "A",
    "AC": "D",
    "BD": "A",
    "AD": "B",
    "BC": "D"
}

def krippendorff_alpha_nominal(ratings_list, categories=ALL_LABELS):
    """
    Computes nominal Krippendorff's alpha for items with >=2 raters per item.
    """
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    coincidence = np.zeros((k, k), dtype=float)

    for item_labels in ratings_list:
        valid = [c for c in item_labels if c in cat_to_idx]
        m_u = len(valid)
        if m_u < 2:
            continue
        for i in range(m_u):
            for j in range(m_u):
                if i == j:
                    continue
                c_i = cat_to_idx[valid[i]]
                c_j = cat_to_idx[valid[j]]
                coincidence[c_i, c_j] += 1.0 / (m_u - 1.0)

    n_total = coincidence.sum()
    if n_total <= 1:
        return 0.0
    n_c = coincidence.sum(axis=1)
    d_o = n_total - np.trace(coincidence)
    d_e = (n_total * n_total - np.sum(n_c * n_c)) / (n_total - 1.0)
    if d_e <= 1e-12:
        return 1.0
    return float(1.0 - (d_o / d_e))

if __name__ == "__main__":
    print("=== HUMAN EVALUATION: INTER-ANNOTATOR AGREEMENT & DISAGREEMENT EXPORT ===")
    annotator_dfs = {}
    for ann in ["A", "B", "C", "D"]:
        path = os.path.join(HUMAN_DIR, f"annotator_{ann}.xlsx")
        df_a = pd.read_excel(path)
        df_a["annotator"] = ann
        annotator_dfs[ann] = df_a

    all_ann = pd.concat(list(annotator_dfs.values()), ignore_index=True)
    all_ann["primary_label"] = all_ann["primary_label"].fillna("").astype(str).str.strip()
    all_ann["multi_intent"] = all_ann["multi_intent"].fillna("").astype(str).str.strip()
    all_ann["secondary_label"] = all_ann["secondary_label"].fillna("").astype(str).str.strip()
    all_ann["unsure"] = all_ann["unsure"].fillna("").astype(str).str.strip()
    all_ann["note"] = all_ann["note"].fillna("").astype(str).str.strip()

    # Group by item_id (each H001..H200 appears in exactly 2 annotator files)
    pair_records = []
    disagreements = []
    ratings_for_alpha = []

    for item_id, grp in all_ann.groupby("item_id"):
        grp_sorted = grp.sort_values("annotator")
        if len(grp_sorted) != 2:
            continue
        r1 = grp_sorted.iloc[0]
        r2 = grp_sorted.iloc[1]
        pair_name = f"{r1['annotator']}{r2['annotator']}"
        l1 = r1["primary_label"]
        l2 = r2["primary_label"]
        if not l1 or not l2:
            raise ValueError(f"Missing primary_label for {item_id} in pair {pair_name}! Fill all xlsx rows before running.")

        ratings_for_alpha.append([l1, l2])
        agree = (l1 == l2)
        pair_records.append({
            "item_id": item_id,
            "pair": pair_name,
            "ann_1": r1["annotator"],
            "ann_2": r2["annotator"],
            "label_1": l1,
            "label_2": l2,
            "multi_1": r1["multi_intent"],
            "multi_2": r2["multi_intent"],
            "sec_1": r1["secondary_label"],
            "sec_2": r2["secondary_label"],
            "agree": agree,
            "text": r1["text"]
        })

        if not agree:
            disagreements.append({
                "item_id": item_id,
                "pair": pair_name,
                "assigned_adjudicator": ADJUDICATOR_MAP.get(pair_name, "Team"),
                "text": r1["text"],
                "annotator_1": r1["annotator"],
                "primary_label_1": l1,
                "multi_intent_1": r1["multi_intent"],
                "secondary_label_1": r1["secondary_label"],
                "note_1": r1["note"],
                "annotator_2": r2["annotator"],
                "primary_label_2": l2,
                "multi_intent_2": r2["multi_intent"],
                "secondary_label_2": r2["secondary_label"],
                "note_2": r2["note"],
                "adjudicated_label": ""  # Left blank for third annotator outside the pair
            })

    pairs_df = pd.DataFrame(pair_records)
    pairs_df.to_csv(os.path.join(HUMAN_DIR, "merged_pair_annotations.csv"), index=False, encoding="utf-8")

    # Compute per-pair percent agreement and Cohen's kappa
    pair_stats = []
    for p_name, p_grp in pairs_df.groupby("pair"):
        pct_agree = float(p_grp["agree"].mean())
        kappa = float(cohen_kappa_score(p_grp["label_1"], p_grp["label_2"], labels=ALL_LABELS))
        pair_stats.append({
            "pair": p_name,
            "n_items": len(p_grp),
            "percent_agreement": round(pct_agree, 4),
            "cohens_kappa": round(kappa, 4)
        })

    overall_pct = float(pairs_df["agree"].mean())
    overall_alpha = krippendorff_alpha_nominal(ratings_for_alpha, ALL_LABELS)

    summary = {
        "total_items_evaluated": len(pairs_df),
        "overall_percent_agreement": round(overall_pct, 4),
        "overall_krippendorff_alpha_nominal": round(overall_alpha, 4),
        "total_disagreements": len(disagreements),
        "per_pair_agreement": pair_stats
    }

    with open(os.path.join(HUMAN_DIR, "agreement_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    dis_df = pd.DataFrame(disagreements)
    dis_path = os.path.join(HUMAN_DIR, "disagreements.csv")
    dis_df.to_csv(dis_path, index=False, encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved {len(dis_df)} disagreements to {dis_path} (fill 'adjudicated_label' column before running evaluate_vs_human.py).")
