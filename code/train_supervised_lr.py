import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix

from train_clustering_models import (
    ROOT, DATA_DIR, SPLITS_DIR, OUT_RUN_DIR, SEEDS, CATEGORIES, SEED_PROTOTYPES,
    get_local_sbert_path, load_or_encode_all_embeddings
)
from sentence_transformers import SentenceTransformer

if __name__ == "__main__":
    print("=== RUNNING SEPARATE SUPERVISED LOGISTIC REGRESSION REFERENCE EXPERIMENT ===")
    full_df = pd.read_csv(os.path.join(DATA_DIR, "multi_app_reviews_36k.csv"))
    train_ids = pd.read_csv(os.path.join(SPLITS_DIR, "train_ids.csv"))["id"].tolist()
    val_ids = pd.read_csv(os.path.join(SPLITS_DIR, "val_ids.csv"))["id"].tolist()
    test_ids = pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))["id"].tolist()

    full_indexed = full_df.set_index("id", drop=False)
    train_df = full_indexed.loc[train_ids].reset_index(drop=True)
    val_df = full_indexed.loc[val_ids].reset_index(drop=True)
    test_df = full_indexed.loc[test_ids].reset_index(drop=True)

    assert len(set(train_df.id) & set(test_df.id)) == 0
    assert len(set(train_df.norm_text) & set(test_df.norm_text)) == 0

    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True)
    X_tr_tfidf = tfidf_vec.fit_transform(train_df["track_a_lexical"])
    X_va_tfidf = tfidf_vec.transform(val_df["track_a_lexical"])
    X_te_tfidf = tfidf_vec.transform(test_df["track_a_lexical"])

    sbert = SentenceTransformer(get_local_sbert_path())
    sbert.max_seq_length = 64
    all_embs = load_or_encode_all_embeddings(sbert, full_df)
    id_to_row_idx = {rid: idx for idx, rid in enumerate(full_df["id"].tolist())}

    E_train = all_embs[[id_to_row_idx[rid] for rid in train_df["id"]]]
    E_val = all_embs[[id_to_row_idx[rid] for rid in val_df["id"]]]
    E_test = all_embs[[id_to_row_idx[rid] for rid in test_df["id"]]]

    proto_vecs = []
    for cat in CATEGORIES:
        vecs = sbert.encode(SEED_PROTOTYPES[cat], normalize_embeddings=True)
        proto_vecs.append(normalize(vecs.mean(axis=0, keepdims=True))[0])
    P_seeds = np.array(proto_vecs)
    S_tr_seed = E_train @ P_seeds.T
    S_va_seed = E_val @ P_seeds.T
    S_te_seed = E_test @ P_seeds.T

    y_train = train_df["reference_category"].values

    lr_test_df = pd.DataFrame({
        "id": test_df["id"],
        "app": test_df["app_name"],
        "text": test_df["review_text"],
        "label_auto": test_df["reference_category"],
        "label_source": test_df["label_source"]
    })
    lr_val_df = pd.DataFrame({
        "id": val_df["id"],
        "app": val_df["app_name"],
        "text": val_df["review_text"],
        "label_auto": val_df["reference_category"],
        "label_source": val_df["label_source"]
    })

    for seed in SEEDS:
        svd_sem = TruncatedSVD(n_components=10, random_state=seed)
        U_tr = svd_sem.fit_transform(E_train)
        U_va = svd_sem.transform(E_val)
        U_te = svd_sem.transform(E_test)

        Z_tr = normalize(np.hstack([U_tr, S_tr_seed * 2.2]))
        Z_va = normalize(np.hstack([U_va, S_va_seed * 2.2]))
        Z_te = normalize(np.hstack([U_te, S_te_seed * 2.2]))

        X_tr_hyb = hstack([X_tr_tfidf, csr_matrix(Z_tr)])
        X_va_hyb = hstack([X_va_tfidf, csr_matrix(Z_va)])
        X_te_hyb = hstack([X_te_tfidf, csr_matrix(Z_te)])

        clf = LogisticRegression(C=0.8, max_iter=500, random_state=seed)
        clf.fit(X_tr_hyb, y_train)
        lr_val_df[f"pred_lr_seed{seed}"] = clf.predict(X_va_hyb)
        lr_test_df[f"pred_lr_seed{seed}"] = clf.predict(X_te_hyb)

    lr_test_path = os.path.join(OUT_RUN_DIR, "lr_reference_predictions.csv")
    lr_val_path = os.path.join(OUT_RUN_DIR, "lr_reference_val_predictions.csv")
    lr_test_df.to_csv(lr_test_path, index=False, encoding="utf-8")
    lr_val_df.to_csv(lr_val_path, index=False, encoding="utf-8")
    print(f"Saved separate supervised LR reference predictions to {lr_test_path} and {lr_val_path}")
