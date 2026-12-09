import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

from build_multi_app_dataset import BUG_REGEX, FEATURE_REGEX as NEW_FEATURE_REGEX, COMPLAINT_REGEX

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
DATA_DIR = os.path.join(ROOT, "data")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OUT_RUN_DIR = os.path.join(ROOT, "outputs", "clean_run_20261130")
BACKUP_OLD_TEST = os.path.join(ROOT, "results", "backup_before_dataset_rebuild", "multi_app_heldout_test.csv")

SEEDS = [13, 42, 2026]
CATEGORIES = ["Bug_Report", "Feature_Request", "General_Complaint"]

# Old FEATURE_REGEX with custom\w*
OLD_FEATURE_REGEX = re.compile(
    r"\b(please add|wish (it|there|you)|would be (great|nice|better) if|should add|need(s)? to add|"
    r"bring back|feature request|missing feature|add (a |an |the )?(option|feature|button|mode|support|ability)|"
    r"dark mode|sleep timer|custom\w*|allow us to|can you add|hope you add|needs? a way to|suggestion)\b",
    re.IGNORECASE
)

def assign_with_feature_regex(text, rating, feat_regex):
    bug_matches = len(BUG_REGEX.findall(str(text)))
    feat_matches = len(feat_regex.findall(str(text)))
    comp_matches = len(COMPLAINT_REGEX.findall(str(text)))

    active_classes = int(bug_matches > 0) + int(feat_matches > 0) + int(comp_matches > 0)
    if active_classes == 0:
        l_source = "star_only"
    elif active_classes == 1:
        l_source = "single_rule"
    else:
        l_source = "multi_rule"

    if feat_matches > 0 and feat_matches >= bug_matches and feat_matches >= comp_matches:
        return "Feature_Request", l_source
    if bug_matches > 0 and bug_matches >= comp_matches:
        return "Bug_Report", l_source
    if comp_matches > 0:
        return "General_Complaint", l_source

    if rating <= 2:
        return "General_Complaint", "star_only"
    elif rating == 3:
        return "Bug_Report", "star_only"
    else:
        return "Feature_Request", "star_only"

def map_clusters(c_train, y_train, src_train, exclude_star_only, n_clusters=15):
    if exclude_star_only:
        mask_valid = (src_train != "star_only")
        c_tr = c_train[mask_valid]
        y_tr = y_train[mask_valid]
    else:
        c_tr = c_train
        y_tr = y_train

    mapping = {}
    for c in range(n_clusters):
        m = (c_tr == c)
        if np.sum(m) == 0:
            mapping[c] = "General_Complaint"
        else:
            vals, counts = np.unique(y_tr[m], return_counts=True)
            mapping[c] = str(vals[np.argmax(counts)])
    return mapping

if __name__ == "__main__":
    print("=== SECTION 2: 2x2 ABLATION FOR TF-IDF + K-Means (K=15) ON FROZEN SPLIT ===")
    full_df = pd.read_csv(os.path.join(DATA_DIR, "multi_app_reviews_36k.csv"))
    train_ids = pd.read_csv(os.path.join(SPLITS_DIR, "train_ids.csv"))["id"].tolist()
    test_ids = pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))["id"].tolist()

    full_indexed = full_df.set_index("id", drop=False)
    train_df = full_indexed.loc[train_ids].reset_index(drop=True)
    test_df = full_indexed.loc[test_ids].reset_index(drop=True)

    # Compute Old Regex vs New Regex labels on Train and Test
    tr_old = [assign_with_feature_regex(t, r, OLD_FEATURE_REGEX) for t, r in zip(train_df["review_text"], train_df["rating"])]
    te_old = [assign_with_feature_regex(t, r, OLD_FEATURE_REGEX) for t, r in zip(test_df["review_text"], test_df["rating"])]
    y_tr_old = np.array([x[0] for x in tr_old])
    src_tr_old = np.array([x[1] for x in tr_old])
    y_te_old = np.array([x[0] for x in te_old])
    src_te_old = np.array([x[1] for x in te_old])

    tr_new = [assign_with_feature_regex(t, r, NEW_FEATURE_REGEX) for t, r in zip(train_df["review_text"], train_df["rating"])]
    te_new = [assign_with_feature_regex(t, r, NEW_FEATURE_REGEX) for t, r in zip(test_df["review_text"], test_df["rating"])]
    y_tr_new = np.array([x[0] for x in tr_new])
    src_tr_new = np.array([x[1] for x in tr_new])
    y_te_new = np.array([x[0] for x in te_new])
    src_te_new = np.array([x[1] for x in te_new])

    # Fit TF-IDF and K-Means (K=15) across the 3 seeds (note: clustering itself uses zero labels!)
    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True)
    X_tr = tfidf_vec.fit_transform(train_df["track_a_lexical"])
    X_te = tfidf_vec.transform(test_df["track_a_lexical"])

    c_train_per_seed = {}
    c_test_per_seed = {}
    for seed in SEEDS:
        km = KMeans(n_clusters=15, random_state=seed, n_init=10, max_iter=300)
        c_train_per_seed[seed] = km.fit_predict(X_tr)
        c_test_per_seed[seed] = km.predict(X_te)

    conditions = [
        ("Old_Regex (custom\\w*)", "star_only_included", y_tr_old, src_tr_old, y_te_old, False),
        ("Old_Regex (custom\\w*)", "star_only_excluded", y_tr_old, src_tr_old, y_te_old, True),
        ("New_Regex (customization|customize|customizable)", "star_only_included", y_tr_new, src_tr_new, y_te_new, False),
        ("New_Regex (customization|customize|customizable)", "star_only_excluded", y_tr_new, src_tr_new, y_te_new, True),
    ]

    ablation_rows = []
    for regex_name, map_rule, y_tr, src_tr, y_te, excl_star in conditions:
        seed_f1s = []
        for seed in SEEDS:
            mapping = map_clusters(c_train_per_seed[seed], y_tr, src_tr, excl_star, 15)
            preds = np.array([mapping[c] for c in c_test_per_seed[seed]])
            f1 = float(f1_score(y_te, preds, average="macro", labels=CATEGORIES, zero_division=0))
            seed_f1s.append(f1)
        m = float(np.mean(seed_f1s))
        s = float(np.std(seed_f1s, ddof=1))
        ablation_rows.append({
            "Label_Rule": regex_name,
            "Cluster_Mapping_Rule": map_rule,
            "Seed13_Macro_F1": round(seed_f1s[0], 4),
            "Seed42_Macro_F1": round(seed_f1s[1], 4),
            "Seed2026_Macro_F1": round(seed_f1s[2], 4),
            "Mean_Macro_F1": round(m, 4),
            "Std_Macro_F1": round(s, 4),
            "Macro_F1_Mean_Std": f"{m:.4f} ± {s:.4f}"
        })

    df_ablation = pd.DataFrame(ablation_rows)
    ablation_csv_path = os.path.join(OUT_RUN_DIR, "ablation_kmeans15.csv")
    df_ablation.to_csv(ablation_csv_path, index=False, encoding="utf-8")
    print("\n--- 2x2 Ablation Table (outputs/clean_run_20261130/ablation_kmeans15.csv) ---")
    print(df_ablation.to_string(index=False))

    # Label transitions on Frozen Test Set (N = 5,400) between Old Regex and New Regex
    changed_mask = (y_te_old != y_te_new)
    n_changed = int(np.sum(changed_mask))
    trans_df = pd.crosstab(
        pd.Series(y_te_old, name="Old_Regex_Label"),
        pd.Series(y_te_new, name="New_Regex_Label")
    )
    print(f"\n--- Label Changes on Frozen Test Set (N = 5,400): {n_changed} records changed label ({n_changed/len(test_df)*100:.2f}%) ---")
    print(trans_df)

    # Multi-rule drop decomposition: 459 (old pre-rebuild test set) -> 219 (new frozen test set)
    multi_new_test_old_regex = int(np.sum(src_te_old == "multi_rule"))
    multi_new_test_new_regex = int(np.sum(src_te_new == "multi_rule"))

    old_test_df = pd.read_csv(BACKUP_OLD_TEST)
    old_te_old_reg = [assign_with_feature_regex(t, r, OLD_FEATURE_REGEX)[1] for t, r in zip(old_test_df["review_text"], old_test_df["rating"])]
    old_te_new_reg = [assign_with_feature_regex(t, r, NEW_FEATURE_REGEX)[1] for t, r in zip(old_test_df["review_text"], old_test_df["rating"])]
    multi_old_test_old_regex = int(sum(1 for x in old_te_old_reg if x == "multi_rule"))
    multi_old_test_new_regex = int(sum(1 for x in old_te_new_reg if x == "multi_rule"))

    details = {
        "changed_test_records_count_on_frozen_test_5400": n_changed,
        "transition_matrix_old_to_new_on_frozen_test_5400": trans_df.to_dict(),
        "multi_rule_decomposition": {
            "old_test_set_5399_with_old_regex": multi_old_test_old_regex,
            "old_test_set_5399_with_new_regex": multi_old_test_new_regex,
            "drop_on_old_test_solely_from_regex_fix": multi_old_test_old_regex - multi_old_test_new_regex,
            "new_frozen_test_5400_with_old_regex": multi_new_test_old_regex,
            "new_frozen_test_5400_with_new_regex": multi_new_test_new_regex,
            "drop_on_new_test_solely_from_regex_fix": multi_new_test_old_regex - multi_new_test_new_regex,
            "total_drop_459_to_219": multi_old_test_old_regex - multi_new_test_new_regex
        }
    }
    with open(os.path.join(OUT_RUN_DIR, "ablation_kmeans15_details.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print("\n--- Multi-Rule Drop Decomposition (459 -> 219) ---")
    print(json.dumps(details["multi_rule_decomposition"], indent=2))
