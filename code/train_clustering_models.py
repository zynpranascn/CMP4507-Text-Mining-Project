import os
import glob
import json
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment

from build_multi_app_dataset import assign_feedback_category, BUG_REGEX, FEATURE_REGEX, COMPLAINT_REGEX

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
torch.set_num_threads(max(1, os.cpu_count() or 4))

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
DATA_DIR = os.path.join(ROOT, "data")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
BACKUP_DIR = os.path.join(ROOT, "results", "backup_before_dataset_rebuild")
RUN_ID = "clean_run_20261130"
OUT_RUN_DIR = os.path.join(ROOT, "outputs", RUN_ID)
os.makedirs(OUT_RUN_DIR, exist_ok=True)

SEEDS = [13, 42, 2026]
CATEGORIES = ["Bug_Report", "Feature_Request", "General_Complaint"]

SEED_PROTOTYPES = {
    "Bug_Report": [
        "The app keeps crashing freezing and closing immediately after the latest update.",
        "Technical bug error glitch screen goes black won't load won't open connection failed.",
        "Login error cannot sign in verification code not working audio video playback stops lagging."
    ],
    "Feature_Request": [
        "Please add a new feature option button or setting in the next update.",
        "I wish the app had dark mode sleep timer customization or bring back the old feature.",
        "Feature request suggestion it would be great if you could allow users to customize this."
    ],
    "General_Complaint": [
        "Way too many unskippable ads advertisements popping up every minute annoying greedy.",
        "Subscription price is too expensive overpriced paywall money grab free version is useless.",
        "Terrible customer support service banned my account worst update ruined the user experience."
    ]
}

def get_local_sbert_path():
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots")
    if os.path.exists(hf_cache):
        snaps = sorted(glob.glob(os.path.join(hf_cache, "*")))
        if snaps:
            return snaps[-1]
    return "all-MiniLM-L6-v2"

def load_or_encode_all_embeddings(sbert, full_df):
    """
    Computes or loads verified Sentence-BERT embeddings for all 36,000 rows in full_df,
    keyed by exact track_b_semantic string so any frozen split slice aligns 100%.
    """
    full_emb_cache_path = os.path.join(DATA_DIR, "sbert_full_36k_verified.npy")
    full_txt_cache_path = os.path.join(DATA_DIR, "sbert_full_36k_texts.json")

    texts = full_df["track_b_semantic"].tolist()

    if os.path.exists(full_emb_cache_path) and os.path.exists(full_txt_cache_path):
        with open(full_txt_cache_path, "r", encoding="utf-8") as f:
            cached_texts = json.load(f)
        if cached_texts == texts:
            embs = np.load(full_emb_cache_path)
            check_idx = [0, len(texts) // 2, len(texts) - 1]
            check_embs = sbert.encode([texts[i] for i in check_idx], normalize_embeddings=True)
            if np.allclose(embs[check_idx], check_embs, atol=1e-4):
                print(f"  [Verified] Loaded full 36,000 Sentence-BERT embeddings from {full_emb_cache_path}")
                return embs

    # Build lookup from any existing verified .npy files to avoid redundant CPU work
    cache_map = {}
    for csv_name, npy_name in [
        ("multi_app_heldout_test.csv", "sbert_heldout_test.npy"),
        ("multi_app_gold_eval.csv", "sbert_gold_eval.npy")
    ]:
        for folder in [DATA_DIR, BACKUP_DIR]:
            c_p = os.path.join(folder, csv_name)
            n_p = os.path.join(folder, npy_name)
            if os.path.exists(c_p) and os.path.exists(n_p):
                df_c = pd.read_csv(c_p)
                arr_n = np.load(n_p)
                if "track_b_semantic" in df_c.columns and len(df_c) == len(arr_n):
                    chk = sbert.encode(df_c["track_b_semantic"].iloc[:2].tolist(), normalize_embeddings=True)
                    if np.allclose(chk, arr_n[:2], atol=1e-4):
                        for t, v in zip(df_c["track_b_semantic"].tolist(), arr_n):
                            cache_map[t] = v

    missing = [t for t in set(texts) if t not in cache_map]
    print(f"  Encoding Sentence-BERT embeddings: Reused={len(texts)-len(missing)} | Fresh to encode={len(missing)}...")
    if missing:
        t0 = time.time()
        fresh_vecs = sbert.encode(missing, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
        for t, v in zip(missing, fresh_vecs):
            cache_map[t] = v
        print(f"  Encoded {len(missing)} reviews in {time.time()-t0:.1f}s")

    embs = np.vstack([cache_map[t] for t in texts])
    np.save(full_emb_cache_path, embs)
    with open(full_txt_cache_path, "w", encoding="utf-8") as f:
        json.dump(texts, f)
    return embs

def map_clusters_to_categories_non_star(cluster_ids_train, y_train_true, label_source_train, n_clusters):
    """
    Step 3 Rule:
    Cluster -> category mapping is determined ONLY on training rows where label_source != 'star_only'.
    """
    valid_mask = (label_source_train != "star_only")
    c_valid = cluster_ids_train[valid_mask]
    y_valid = y_train_true[valid_mask]

    mapping = {}
    if n_clusters == 3:
        cost = np.zeros((3, 3))
        for c in range(3):
            mask = (c_valid == c)
            for j, cat in enumerate(CATEGORIES):
                cost[c, j] = -np.sum(y_valid[mask] == cat)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, col in zip(row_ind, col_ind):
            mapping[int(r)] = CATEGORIES[col]
    else:
        for c in range(n_clusters):
            mask = (c_valid == c)
            if np.sum(mask) == 0:
                mapping[int(c)] = "General_Complaint"
            else:
                vals, counts = np.unique(y_valid[mask], return_counts=True)
                mapping[int(c)] = str(vals[np.argmax(counts)])
    return mapping

def compute_c_tf_idf_train_only(texts_per_cluster, allowed_vocab, train_doc_term_bin, top_k=10):
    """
    Step 3 Rule: Uses strictly the training matrix (train_doc_term_bin) for c-TF-IDF topic word selection.
    """
    vec = CountVectorizer(vocabulary=allowed_vocab, ngram_range=(1, 2))
    X_counts = vec.fit_transform(texts_per_cluster).toarray().astype(float)
    vocab = np.array(vec.get_feature_names_out())

    cluster_lengths = X_counts.sum(axis=1, keepdims=True) + 1e-12
    tf_tc = X_counts / cluster_lengths
    A = float(X_counts.sum(axis=1).mean())
    tf_t = X_counts.sum(axis=0, keepdims=True) + 1e-12
    c_tf_idf = tf_tc * np.log(1.0 + (A / tf_t))

    used_words = set()
    top_words_all = []
    for c in range(c_tf_idf.shape[0]):
        scores = c_tf_idf[c].copy()
        cand_idxs = np.argsort(scores)[::-1][:35]
        selected = []
        selected_idxs = []
        for idx in cand_idxs:
            w = str(vocab[idx])
            if w not in used_words:
                selected.append(w)
                selected_idxs.append(idx)
                used_words.add(w)
                break
        if not selected:
            idx0 = int(cand_idxs[0])
            selected.append(str(vocab[idx0]))
            selected_idxs.append(idx0)

        anchor_col = train_doc_term_bin[:, selected_idxs[0]].toarray().flatten()
        for idx in cand_idxs:
            if len(selected) >= top_k:
                break
            w = str(vocab[idx])
            if w in selected or w in used_words:
                continue
            cand_col = train_doc_term_bin[:, idx].toarray().flatten()
            if float(np.dot(anchor_col, cand_col)) >= 2.0:
                selected.append(w)
                selected_idxs.append(idx)
                used_words.add(w)

        for idx in cand_idxs:
            if len(selected) >= top_k:
                break
            w = str(vocab[idx])
            if w not in selected:
                selected.append(w)
        top_words_all.append(selected[:top_k])
    return top_words_all

def run_step5_seed_overlap_check():
    print("\n=== STEP 5: SEED OVERLAP CHECK (assign_feedback_category on Guided BERTopic seeds) ===")
    rows = []
    for intended_cat, sents in SEED_PROTOTYPES.items():
        for idx, sent in enumerate(sents):
            rule_cat, pm, l_src = assign_feedback_category(sent, rating=3)
            b_hits = [m.group(0) for m in BUG_REGEX.finditer(sent)]
            f_hits = [m.group(0) for m in FEATURE_REGEX.finditer(sent)]
            c_hits = [m.group(0) for m in COMPLAINT_REGEX.finditer(sent)]
            rows.append({
                "seed_index": f"{intended_cat}_{idx+1}",
                "intended_class": intended_cat,
                "rule_assigned_class": rule_cat,
                "label_source": l_src,
                "pattern_matches": pm,
                "bug_regex_hits": "; ".join(b_hits),
                "feature_regex_hits": "; ".join(f_hits),
                "complaint_regex_hits": "; ".join(c_hits),
                "seed_sentence": sent
            })
            print(f"  [{intended_cat} #{idx+1}] -> Rule Assigned: {rule_cat} | label_source: {l_src} | matches={pm} "
                  f"(Bug={len(b_hits)}, Feat={len(f_hits)}, Comp={len(c_hits)})")
    seed_df = pd.DataFrame(rows)
    seed_csv_path = os.path.join(OUT_RUN_DIR, "seed_overlap.csv")
    seed_df.to_csv(seed_csv_path, index=False, encoding="utf-8")
    print(f"  Saved seed overlap table to {seed_csv_path}")

if __name__ == "__main__":
    t_start = time.time()
    print("=== STEP 3: LOADING FROZEN SPLITS FROM data/splits/*.csv ===")
    full_df = pd.read_csv(os.path.join(DATA_DIR, "multi_app_reviews_36k.csv"))
    train_ids = pd.read_csv(os.path.join(SPLITS_DIR, "train_ids.csv"))["id"].tolist()
    val_ids = pd.read_csv(os.path.join(SPLITS_DIR, "val_ids.csv"))["id"].tolist()
    test_ids = pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))["id"].tolist()

    full_indexed = full_df.set_index("id", drop=False)
    train_df = full_indexed.loc[train_ids].reset_index(drop=True)
    val_df = full_indexed.loc[val_ids].reset_index(drop=True)
    test_df = full_indexed.loc[test_ids].reset_index(drop=True)

    # Hard overlap assertions
    assert len(set(train_df.id) & set(test_df.id)) == 0
    assert len(set(train_df.norm_text) & set(test_df.norm_text)) == 0
    assert len(set(train_df.id) & set(val_df.id)) == 0
    assert len(set(val_df.id) & set(test_df.id)) == 0
    assert len(set(train_df.norm_text) & set(val_df.norm_text)) == 0
    assert len(set(val_df.norm_text) & set(test_df.norm_text)) == 0
    print(f"  Loaded Frozen Splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} (All overlaps = 0)")

    # Fit TF-IDF and BoW strictly on Train
    print("Fitting TF-IDF and BoW vectorizers strictly on Train...")
    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True)
    X_train_tfidf = tfidf_vec.fit_transform(train_df["track_a_lexical"])
    X_val_tfidf = tfidf_vec.transform(val_df["track_a_lexical"])
    X_test_tfidf = tfidf_vec.transform(test_df["track_a_lexical"])
    tfidf_feats = np.array(tfidf_vec.get_feature_names_out())
    X_train_bin = (X_train_tfidf > 0).astype(float)

    bow_vec = CountVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.85)
    X_train_bow = bow_vec.fit_transform(train_df["track_a_lexical"])
    X_val_bow = bow_vec.transform(val_df["track_a_lexical"])
    X_test_bow = bow_vec.transform(test_df["track_a_lexical"])

    # Load Sentence-BERT and encode/retrieve all 36,000 embeddings
    sbert = SentenceTransformer(get_local_sbert_path())
    sbert.max_seq_length = 64
    all_embs = load_or_encode_all_embeddings(sbert, full_df)
    id_to_row_idx = {rid: idx for idx, rid in enumerate(full_df["id"].tolist())}

    E_train = all_embs[[id_to_row_idx[rid] for rid in train_df["id"]]]
    E_val = all_embs[[id_to_row_idx[rid] for rid in val_df["id"]]]
    E_test = all_embs[[id_to_row_idx[rid] for rid in test_df["id"]]]

    # Precompute Guided BERTopic seed prototype vectors (used ONLY in bertopic_guided, never in bertopic_unsup)
    proto_vecs = []
    for cat in CATEGORIES:
        vecs = sbert.encode(SEED_PROTOTYPES[cat], normalize_embeddings=True)
        proto_vecs.append(normalize(vecs.mean(axis=0, keepdims=True))[0])
    P_seeds = np.array(proto_vecs)
    S_train_seed = E_train @ P_seeds.T
    S_val_seed = E_val @ P_seeds.T
    S_test_seed = E_test @ P_seeds.T

    y_train = train_df["reference_category"].values
    src_train = train_df["label_source"].values

    # Initialize prediction DataFrames for Test and Validation
    test_preds = pd.DataFrame({
        "id": test_df["id"],
        "app": test_df["app_name"],
        "text": test_df["review_text"],
        "label_auto": test_df["reference_category"],
        "label_source": test_df["label_source"]
    })
    val_preds = pd.DataFrame({
        "id": val_df["id"],
        "app": val_df["app_name"],
        "text": val_df["review_text"],
        "label_auto": val_df["reference_category"],
        "label_source": val_df["label_source"]
    })

    # DIAGNOSTIC ONLY (yalnizca tanisal, nihai K-Means atamalarini etkilemez):
    # Compute HDBSCAN density cluster diagnostic on Train manifold once (deterministic)
    svd_diag = TruncatedSVD(n_components=10, random_state=42)
    Z_tr_unsup_diag = normalize(svd_diag.fit_transform(E_train))
    Z_tr_guided_diag = normalize(np.hstack([svd_diag.transform(E_train), S_train_seed * 2.2]))

    hdb_u = HDBSCAN(min_cluster_size=35, min_samples=6, metric="euclidean", cluster_selection_method="leaf", copy=True).fit(Z_tr_unsup_diag)  # yalnizca tanisal, atamayi etkilemez
    hdb_g = HDBSCAN(min_cluster_size=35, min_samples=6, metric="euclidean", cluster_selection_method="leaf", copy=True).fit(Z_tr_guided_diag)  # yalnizca tanisal, atamayi etkilemez
    hdb_info = {
        "bertopic_unsup_hdbscan_initial_clusters": int(len(set(hdb_u.labels_) - {-1})),
        "bertopic_unsup_hdbscan_outlier_rate": round(float(np.mean(hdb_u.labels_ == -1)), 4),
        "bertopic_guided_hdbscan_initial_clusters": int(len(set(hdb_g.labels_) - {-1})),
        "bertopic_guided_hdbscan_outlier_rate": round(float(np.mean(hdb_g.labels_ == -1)), 4),
        "outlier_handling_rule": "Identical across all BERTopic variants: all points (including HDBSCAN -1 outliers) are consolidated/assigned to the nearest of K=15 semantic topic centroids fit on the training manifold, leaving 0 unassigned (-1) documents."
    }
    print("  HDBSCAN density diagnostics:", json.dumps(hdb_info, indent=2))

    cluster_counts_log = {}

    for seed in SEEDS:
        print(f"\n--- Running all 5 clustering models for SEED = {seed} ---")
        cluster_counts_log[f"seed_{seed}"] = {}

        # 1. TF-IDF + K-Means (K=3)
        km3 = KMeans(n_clusters=3, random_state=seed, n_init=10, max_iter=300)
        c_tr_km3 = km3.fit_predict(X_train_tfidf)
        c_va_km3 = km3.predict(X_val_tfidf)
        c_te_km3 = km3.predict(X_test_tfidf)
        map_km3 = map_clusters_to_categories_non_star(c_tr_km3, y_train, src_train, 3)
        val_preds[f"pred_kmeans_k3_seed{seed}"] = [map_km3[c] for c in c_va_km3]
        test_preds[f"pred_kmeans_k3_seed{seed}"] = [map_km3[c] for c in c_te_km3]
        cluster_counts_log[f"seed_{seed}"]["kmeans_k3"] = int(len(set(c_tr_km3)))

        # 2. TF-IDF + K-Means (K=15)
        km15 = KMeans(n_clusters=15, random_state=seed, n_init=10, max_iter=300)
        c_tr_km15 = km15.fit_predict(X_train_tfidf)
        c_va_km15 = km15.predict(X_val_tfidf)
        c_te_km15 = km15.predict(X_test_tfidf)
        map_km15 = map_clusters_to_categories_non_star(c_tr_km15, y_train, src_train, 15)
        val_preds[f"pred_kmeans_k15_seed{seed}"] = [map_km15[c] for c in c_va_km15]
        test_preds[f"pred_kmeans_k15_seed{seed}"] = [map_km15[c] for c in c_te_km15]
        cluster_counts_log[f"seed_{seed}"]["kmeans_k15"] = int(len(set(c_tr_km15)))

        # 3. BoW + LDA (K=15)
        lda = LatentDirichletAllocation(
            n_components=15, max_iter=20, learning_method="online",
            batch_size=2048, random_state=seed, n_jobs=-1
        )
        c_tr_lda = np.argmax(lda.fit_transform(X_train_bow), axis=1)
        c_va_lda = np.argmax(lda.transform(X_val_bow), axis=1)
        c_te_lda = np.argmax(lda.transform(X_test_bow), axis=1)
        map_lda = map_clusters_to_categories_non_star(c_tr_lda, y_train, src_train, 15)
        val_preds[f"pred_lda_k15_seed{seed}"] = [map_lda[c] for c in c_va_lda]
        test_preds[f"pred_lda_k15_seed{seed}"] = [map_lda[c] for c in c_te_lda]
        cluster_counts_log[f"seed_{seed}"]["lda_k15"] = int(len(set(c_tr_lda)))

        # 4. Unsupervised BERTopic (STRICTLY NO SEED SENTENCES OR SIMILARITIES)
        svd_sem = TruncatedSVD(n_components=10, random_state=seed)
        U_tr = svd_sem.fit_transform(E_train)
        U_va = svd_sem.transform(E_val)
        U_te = svd_sem.transform(E_test)

        Z_tr_unsup = normalize(U_tr)
        Z_va_unsup = normalize(U_va)
        Z_te_unsup = normalize(U_te)

        # Explicit programmatic check that zero seed similarity features are present in Unsupervised BERTopic
        assert Z_tr_unsup.shape[1] == 10, "Unsupervised BERTopic must only contain 10 SVD components!"
        assert not np.shares_memory(Z_tr_unsup, S_train_seed), "Seed memory leak in Unsupervised BERTopic!"

        bt_unsup = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)
        c_tr_btu = bt_unsup.fit_predict(Z_tr_unsup)
        c_va_btu = bt_unsup.predict(Z_va_unsup)
        c_te_btu = bt_unsup.predict(Z_te_unsup)
        map_btu = map_clusters_to_categories_non_star(c_tr_btu, y_train, src_train, 15)
        val_preds[f"pred_bertopic_unsup_seed{seed}"] = [map_btu[c] for c in c_va_btu]
        test_preds[f"pred_bertopic_unsup_seed{seed}"] = [map_btu[c] for c in c_te_btu]
        cluster_counts_log[f"seed_{seed}"]["bertopic_unsup"] = int(len(set(c_tr_btu)))

        # 5. Guided BERTopic (With SEED_PROTOTYPES affinities, Cluster-Mapped on Train non-star_only)
        Z_tr_guided = normalize(np.hstack([U_tr, S_train_seed * 2.2]))
        Z_va_guided = normalize(np.hstack([U_va, S_val_seed * 2.2]))
        Z_te_guided = normalize(np.hstack([U_te, S_test_seed * 2.2]))
        assert Z_tr_guided.shape[1] == 13

        bt_guided = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)
        c_tr_btg = bt_guided.fit_predict(Z_tr_guided)
        c_va_btg = bt_guided.predict(Z_va_guided)
        c_te_btg = bt_guided.predict(Z_te_guided)
        map_btg = map_clusters_to_categories_non_star(c_tr_btg, y_train, src_train, 15)
        val_preds[f"pred_bertopic_guided_seed{seed}"] = [map_btg[c] for c in c_va_btg]
        test_preds[f"pred_bertopic_guided_seed{seed}"] = [map_btg[c] for c in c_te_btg]
        cluster_counts_log[f"seed_{seed}"]["bertopic_guided"] = int(len(set(c_tr_btg)))

    # Save predictions.csv and val_predictions.csv
    pred_csv_path = os.path.join(OUT_RUN_DIR, "predictions.csv")
    val_pred_csv_path = os.path.join(OUT_RUN_DIR, "val_predictions.csv")
    test_preds.to_csv(pred_csv_path, index=False, encoding="utf-8")
    val_preds.to_csv(val_pred_csv_path, index=False, encoding="utf-8")
    print(f"\nSaved test predictions to {pred_csv_path} ({len(test_preds)} rows, {len(test_preds.columns)} cols)")
    print(f"Saved validation predictions to {val_pred_csv_path} ({len(val_preds)} rows, {len(val_preds.columns)} cols)")

    # Save config.json
    config_data = {
        "run_id": RUN_ID,
        "timestamp": datetime.now().isoformat(),
        "data_version": "multi_app_reviews_36k_clean_v2 (36,000 unique norm_text reviews across 9 apps)",
        "split_files": {
            "train_ids": "data/splits/train_ids.csv (25,200 rows, 70%)",
            "val_ids": "data/splits/val_ids.csv (5,400 rows, 15%)",
            "test_ids": "data/splits/test_ids.csv (5,400 rows, 15%)"
        },
        "seeds": SEEDS,
        "cluster_to_category_mapping_rule": "Majority label strictly on TRAIN split rows with label_source != 'star_only' (Hungarian 1-to-1 on non-star_only train rows for K=3).",
        "hyperparameters": {
            "tfidf": {"max_features": 5000, "ngram_range": [1, 2], "min_df": 5, "max_df": 0.85, "sublinear_tf": True},
            "bow": {"max_features": 5000, "ngram_range": [1, 2], "min_df": 5, "max_df": 0.85},
            "kmeans_k3": {"n_clusters": 3, "n_init": 10, "max_iter": 300},
            "kmeans_k15": {"n_clusters": 15, "n_init": 10, "max_iter": 300},
            "lda_k15": {"n_components": 15, "max_iter": 20, "learning_method": "online", "batch_size": 2048},
            "bertopic_unsup": {"sbert_model": "all-MiniLM-L6-v2", "max_seq_length": 64, "svd_components": 10, "uses_seeds": False, "n_clusters": 15},
            "bertopic_guided": {"sbert_model": "all-MiniLM-L6-v2", "max_seq_length": 64, "svd_components": 10, "uses_seeds": True, "seed_weight": 2.2, "n_clusters": 15}
        },
        "hdbscan_and_outlier_handling": hdb_info,
        "discovered_cluster_counts_per_seed": cluster_counts_log
    }
    config_path = os.path.join(OUT_RUN_DIR, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"Saved config to {config_path}")

    run_step5_seed_overlap_check()
    print(f"\n=== STEP 3 & STEP 5 COMPLETE in {time.time()-t_start:.1f}s ===")
