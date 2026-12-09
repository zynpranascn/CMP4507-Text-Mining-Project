import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score

from build_multi_app_dataset import (
    APP_CONFIGS, RAW_DIR, ENGLISH_COMMON, normalize_text, assign_feedback_category
)
from train_clustering_models import map_clusters_to_categories_non_star

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
DATA_DIR = os.path.join(ROOT, "data")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OUT_RUN_DIR = os.path.join(ROOT, "outputs", "clean_run_20261130")

SEEDS = [13, 42, 2026]
CATEGORIES = ["Bug_Report", "Feature_Request", "General_Complaint"]

def run_star_only_audit():
    print("=== TASK 1: RAW vs SAMPLED (4,000) label_source AUDIT PER APP ===")
    full_sampled = pd.read_csv(os.path.join(DATA_DIR, "multi_app_reviews_36k.csv"))
    rows = []

    for cfg in APP_CONFIGS:
        app = cfg["app_name"]
        path = os.path.join(RAW_DIR, cfg["file"])
        df = pd.read_csv(path, low_memory=False)

        out = pd.DataFrame()
        out["review_text"] = df[cfg["text_col"]].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()
        out["rating"] = pd.to_numeric(df[cfg["rating_col"]], errors="coerce")
        out = out.dropna(subset=["review_text", "rating"])
        out = out[out["rating"].isin([1, 2, 3, 4, 5])].copy()
        out["rating"] = out["rating"].astype(int)
        out["norm_text"] = out["review_text"].apply(normalize_text)
        out = out[out["norm_text"] != ""].drop_duplicates(subset=["norm_text"]).copy()
        out["word_count"] = out["review_text"].str.split().str.len()
        out = out[(out["word_count"] >= 6) & (out["word_count"] <= 120)].copy()
        ascii_ratio = out["review_text"].apply(lambda s: sum(1 for c in s if ord(c) < 128) / max(len(s), 1))
        has_en = out["review_text"].apply(lambda s: bool(ENGLISH_COMMON.search(s)))
        out = out[(ascii_ratio >= 0.90) & has_en].copy()

        cats_info = out.apply(lambda r: assign_feedback_category(r["review_text"], r["rating"]), axis=1)
        raw_src = pd.Series([c[2] for c in cats_info]).value_counts().to_dict()
        raw_cat_regex = pd.Series([c[0] for c in cats_info if c[2] != "star_only"]).value_counts().to_dict()

        sub_samp = full_sampled[full_sampled["app_name"] == app]
        samp_src = sub_samp["label_source"].value_counts().to_dict()

        rows.append({
            "Application": app,
            "Raw_Eligible_Total": len(out),
            "Raw_single_rule": raw_src.get("single_rule", 0),
            "Raw_multi_rule": raw_src.get("multi_rule", 0),
            "Raw_star_only": raw_src.get("star_only", 0),
            "Raw_star_only_Pct": round(raw_src.get("star_only", 0) / max(len(out), 1) * 100, 1),
            "Raw_Regex_Bug_Pool": raw_cat_regex.get("Bug_Report", 0),
            "Raw_Regex_Feat_Pool": raw_cat_regex.get("Feature_Request", 0),
            "Raw_Regex_Comp_Pool": raw_cat_regex.get("General_Complaint", 0),
            "Sampled_4k_single_rule": samp_src.get("single_rule", 0),
            "Sampled_4k_multi_rule": samp_src.get("multi_rule", 0),
            "Sampled_4k_star_only": samp_src.get("star_only", 0),
        })

    df_audit = pd.DataFrame(rows)
    out_path = os.path.join(OUT_RUN_DIR, "star_only_sampling_audit.csv")
    df_audit.to_csv(out_path, index=False, encoding="utf-8")
    print(df_audit.to_string(index=False))
    print(f"Saved star_only sampling audit to {out_path}")

def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=CATEGORIES, zero_division=0))

def mean_std_str(vals):
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1))
    return round(m, 4), round(s, 4), f"{m:.4f} ± {s:.4f}"

def run_representation_ablation():
    print("\n=== TASK 2: 2x2 REPRESENTATION ABLATION (TF-IDF vs SBERT x Full vs SVD-10) ===")
    full_df = pd.read_csv(os.path.join(DATA_DIR, "multi_app_reviews_36k.csv"))
    train_ids = pd.read_csv(os.path.join(SPLITS_DIR, "train_ids.csv"))["id"].tolist()
    test_ids = pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))["id"].tolist()

    full_indexed = full_df.set_index("id", drop=False)
    train_df = full_indexed.loc[train_ids].reset_index(drop=True)
    test_df = full_indexed.loc[test_ids].reset_index(drop=True)

    y_train = train_df["reference_category"].values
    src_train = train_df["label_source"].values
    y_test = test_df["reference_category"].values
    src_test = test_df["label_source"].values

    # Fit TF-IDF strictly on Train
    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True)
    X_tr_tfidf = tfidf_vec.fit_transform(train_df["track_a_lexical"])
    X_te_tfidf = tfidf_vec.transform(test_df["track_a_lexical"])

    # Load verified 384D SBERT embeddings
    all_embs = np.load(os.path.join(DATA_DIR, "sbert_full_36k_verified.npy"))
    id_to_row = {rid: idx for idx, rid in enumerate(full_df["id"].tolist())}
    E_tr_384 = normalize(all_embs[[id_to_row[rid] for rid in train_df["id"]]])
    E_te_384 = normalize(all_embs[[id_to_row[rid] for rid in test_df["id"]]])

    # Define the 4 conditions (all with KMeans(n_clusters=15, n_init=15, max_iter=300))
    def get_features(cond_key, seed):
        if cond_key == "a_tfidf_full_5000d":
            return X_tr_tfidf, X_te_tfidf
        elif cond_key == "b_tfidf_svd10":
            svd = TruncatedSVD(n_components=10, random_state=seed)
            return normalize(svd.fit_transform(X_tr_tfidf)), normalize(svd.transform(X_te_tfidf))
        elif cond_key == "c_sbert_full_384d":
            return E_tr_384, E_te_384
        elif cond_key == "d_sbert_svd10":
            svd = TruncatedSVD(n_components=10, random_state=seed)
            return normalize(svd.fit_transform(E_tr_384)), normalize(svd.transform(E_te_384))
        raise ValueError(cond_key)

    conditions = [
        ("a_tfidf_full_5000d", "TF-IDF Full (5,000D) + K-Means (K=15)"),
        ("b_tfidf_svd10", "TF-IDF + TruncatedSVD(10) + K-Means (K=15)"),
        ("c_sbert_full_384d", "SBERT Full (384D, L2-norm) + K-Means (K=15)"),
        ("d_sbert_svd10", "SBERT + TruncatedSVD(10) + K-Means (K=15)"),
    ]

    masks = {
        "all": np.ones(len(y_test), dtype=bool),
        "single_rule": (src_test == "single_rule"),
        "multi_rule": (src_test == "multi_rule"),
        "star_only": (src_test == "star_only"),
    }

    rows = []
    for cond_key, cond_name in conditions:
        print(f"  Running {cond_name}...")
        scores_by_mask = {k: [] for k in masks}
        for seed in SEEDS:
            Z_tr, Z_te = get_features(cond_key, seed)
            km = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)
            c_tr = km.fit_predict(Z_tr)
            c_te = km.predict(Z_te)
            mapping = map_clusters_to_categories_non_star(c_tr, y_train, src_train, 15)
            preds = np.array([mapping[c] for c in c_te])
            for mk, m_arr in masks.items():
                scores_by_mask[mk].append(macro_f1(y_test[m_arr], preds[m_arr]))

        row = {"Condition_Key": cond_key, "Representation": cond_name}
        for mk in ["all", "single_rule", "multi_rule", "star_only"]:
            m, s, m_str = mean_std_str(scores_by_mask[mk])
            row[f"{mk}_Mean"] = m
            row[f"{mk}_Std"] = s
            row[f"{mk}_Mean_Std"] = m_str
        rows.append(row)

    df_rep = pd.DataFrame(rows)
    out_path = os.path.join(OUT_RUN_DIR, "ablation_representation.csv")
    df_rep.to_csv(out_path, index=False, encoding="utf-8")
    print("\n--- Representation Ablation Table (outputs/clean_run_20261130/ablation_representation.csv) ---")
    print(df_rep[["Representation", "all_Mean_Std", "single_rule_Mean_Std", "multi_rule_Mean_Std", "star_only_Mean_Std"]].to_string(index=False))

if __name__ == "__main__":
    run_star_only_audit()
    run_representation_ablation()
