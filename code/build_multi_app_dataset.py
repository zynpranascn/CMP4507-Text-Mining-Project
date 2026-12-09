import os
import re
import json
import pandas as pd
import numpy as np

RAW_DIR = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal/data/raw"
OUT_DIR = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal/data"
SPLITS_DIR = os.path.join(OUT_DIR, "splits")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SPLITS_DIR, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

APP_CONFIGS = [
    {
        "app_name": "WhatsApp",
        "category": "Communication",
        "file": "whatsapp_scrapped_WhatsApp Messenger_EN.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "ahmadseloabadi/whatsapp-app-reviews-from-google-play-store"
    },
    {
        "app_name": "Spotify",
        "category": "Music & Audio",
        "file": "spotify_raw.csv",
        "text_col": "Review",
        "rating_col": "Rating",
        "date_col": "Time_submitted",
        "thumbs_col": "Total_thumbsup",
        "kaggle_ref": "mfaaris/spotify-app-reviews-2022"
    },
    {
        "app_name": "Instagram",
        "category": "Social Media",
        "file": "instagram_raw.csv",
        "text_col": "review_description",
        "rating_col": "rating",
        "date_col": "review_date",
        "thumbs_col": None,
        "kaggle_ref": "saloni1712/instagram-play-store-reviews"
    },
    {
        "app_name": "Netflix",
        "category": "Entertainment & Video",
        "file": "netflix_raw.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "ashishkumarak/netflix-reviews-playstore-daily-updated"
    },
    {
        "app_name": "TikTok",
        "category": "Social Media",
        "file": "tiktok_raw.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "shivkumarganesh/tiktok-google-play-store-review"
    },
    {
        "app_name": "Uber",
        "category": "Travel & Mobility",
        "file": "uber_raw.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "kanchana1990/uber-customer-reviews-dataset-2024"
    },
    {
        "app_name": "ChatGPT",
        "category": "AI & Productivity",
        "file": "chatgpt_raw.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "ahmadseloabadi/chatgpt-reviews-from-google-play-store"
    },
    {
        "app_name": "Telegram",
        "category": "Communication",
        "file": "telegram_scrapped_Telegram_EN.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "ahmadseloabadi/telegram-app-reviews-from-google-play"
    },
    {
        "app_name": "Reddit",
        "category": "Social Media & Communities",
        "file": "reddit_scrapped_Reddit_EN.csv",
        "text_col": "content",
        "rating_col": "score",
        "date_col": "at",
        "thumbs_col": "thumbsUpCount",
        "kaggle_ref": "ahmadseloabadi/reddit-app-review-from-google-play-store"
    },
]

BUG_REGEX = re.compile(
    r"\b(crash\w*|freez\w*|bug\w*|glitch\w*|error\w*|not working|doesn'?t work|won'?t open|won'?t load|"
    r"keeps? stopping|keeps? closing|black screen|white screen|blank screen|login issue|can'?t log ?in|"
    r"connection error|server error|stuck on|lag\w*|slow loading|update broke|after update|failed to|"
    r"audio stops|sound stops|notification\w* not|Sync issue|battery drain\w*)\b",
    re.IGNORECASE
)

# STEP 1 FIX: Replaced custom\w* strictly with (?:customization|customize|customizable)
FEATURE_REGEX = re.compile(
    r"\b(please add|wish (it|there|you)|would be (great|nice|better) if|should add|need(s)? to add|"
    r"bring back|feature request|missing feature|add (a |an |the )?(option|feature|button|mode|support|ability)|"
    r"dark mode|sleep timer|customization|customize|customizable|allow us to|can you add|hope you add|needs? a way to|suggestion)\b",
    re.IGNORECASE
)

COMPLAINT_REGEX = re.compile(
    r"\b(too many ads|ad(s|vertisements)? every|unskippable ad\w*|expensive|subscription|paywall|greedy|"
    r"money grab|price increase|overpriced|customer service|customer support|banned my|account banned|"
    r"terrible ui|worst update|ruined the app|useless app|waste of time|waste of money|cancel\w* membership|"
    r"premium is|free version)\b",
    re.IGNORECASE
)

APP_MASK_REGEX = re.compile(
    r"\b(whatsapp|spotify|instagram|insta|netflix|tiktok|tik tok|uber|chatgpt|chat gpt|openai|telegram|reddit)\b",
    re.IGNORECASE
)

ENGLISH_COMMON = re.compile(
    r"\b(the|and|to|is|in|it|for|of|not|app|this|with|on|my|that|but|have|are|was|can|you)\b",
    re.IGNORECASE
)

def normalize_text(text):
    """
    Step 2 requirement: lowercase, strip leading/trailing whitespace, collapse multiple spaces -> single space.
    """
    return re.sub(r"\s+", " ", str(text).lower().strip())

def mask_app_names(text):
    text_clean = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text_clean = APP_MASK_REGEX.sub("[APP]", text_clean)
    text_clean = re.sub(r"\s+", " ", text_clean).strip()
    return text_clean

def assign_feedback_category(text, rating=3):
    """
    Step 1 requirement:
    Returns (category, pattern_matches, label_source)
    where label_source is:
      - 'single_rule': matched exactly 1 category regex
      - 'multi_rule': matched >=2 category regexes (tie-breaking priority applied)
      - 'star_only': matched 0 category regexes (assigned by star rating)
    """
    bug_matches = len(BUG_REGEX.findall(str(text)))
    feat_matches = len(FEATURE_REGEX.findall(str(text)))
    comp_matches = len(COMPLAINT_REGEX.findall(str(text)))

    active_classes = int(bug_matches > 0) + int(feat_matches > 0) + int(comp_matches > 0)
    if active_classes == 0:
        l_source = "star_only"
    elif active_classes == 1:
        l_source = "single_rule"
    else:
        l_source = "multi_rule"

    if feat_matches > 0 and feat_matches >= bug_matches and feat_matches >= comp_matches:
        return "Feature_Request", feat_matches, l_source
    if bug_matches > 0 and bug_matches >= comp_matches:
        return "Bug_Report", bug_matches, l_source
    if comp_matches > 0:
        return "General_Complaint", comp_matches, l_source

    if rating <= 2:
        return "General_Complaint", 0, "star_only"
    elif rating == 3:
        return "Bug_Report", 0, "star_only"
    else:
        return "Feature_Request", 0, "star_only"

def run_step1_unit_tests():
    print("=== STEP 1 UNIT TESTS ===")
    # Test 1: "customer service is terrible" must not give Feature signal
    t1 = "customer service is terrible"
    feat_hits_1 = FEATURE_REGEX.findall(t1)
    cat1, pm1, src1 = assign_feedback_category(t1, rating=1)
    assert len(feat_hits_1) == 0, f"Test 1 failed: FEATURE_REGEX matched {feat_hits_1}"
    assert cat1 != "Feature_Request", f"Test 1 failed: got {cat1}"
    print(f"  [PASS] '{t1}' -> feat_hits={feat_hits_1}, assigned=({cat1}, matches={pm1}, label_source={src1})")

    # Test 2: "please add more customization" must be Feature_Request
    t2 = "please add more customization"
    cat2, pm2, src2 = assign_feedback_category(t2, rating=5)
    assert cat2 == "Feature_Request", f"Test 2 failed: got {cat2}"
    print(f"  [PASS] '{t2}' -> assigned=({cat2}, matches={pm2}, label_source={src2})")

    # Test 3: Print label of "app crashes and customer service won't help"
    t3 = "app crashes and customer service won't help"
    cat3, pm3, src3 = assign_feedback_category(t3, rating=1)
    print(f"  [INFO] '{t3}' -> assigned=({cat3}, matches={pm3}, label_source={src3})")

def load_and_sample_app(cfg, seen_global_norm_texts, target_per_app=4000):
    path = os.path.join(RAW_DIR, cfg["file"])
    df = pd.read_csv(path, low_memory=False)

    out = pd.DataFrame()
    out["review_text"] = df[cfg["text_col"]].astype(str).str.replace(r"[\r\n]+", " ", regex=True).str.strip()
    out["rating"] = pd.to_numeric(df[cfg["rating_col"]], errors="coerce")
    if cfg["date_col"] and cfg["date_col"] in df.columns:
        out["review_date"] = df[cfg["date_col"]].astype(str)
    else:
        out["review_date"] = "2024-01-01"

    if cfg["thumbs_col"] and cfg["thumbs_col"] in df.columns:
        out["thumbs_up"] = pd.to_numeric(df[cfg["thumbs_col"]], errors="coerce").fillna(0).astype(int)
    else:
        out["thumbs_up"] = 0

    out = out.dropna(subset=["review_text", "rating"])
    out = out[out["rating"].isin([1, 2, 3, 4, 5])].copy()
    out["rating"] = out["rating"].astype(int)

    # Step 2: Deduplicate on norm_text (lowercase, strip, collapse multiple spaces)
    out["norm_text"] = out["review_text"].apply(normalize_text)
    out = out[out["norm_text"] != ""].copy()
    out = out.drop_duplicates(subset=["norm_text"]).copy()
    out = out[~out["norm_text"].isin(seen_global_norm_texts)].copy()

    # Word count filter: 6 to 120 words
    out["word_count"] = out["review_text"].str.split().str.len()
    out = out[(out["word_count"] >= 6) & (out["word_count"] <= 120)].copy()

    # English & ASCII filter
    ascii_ratio = out["review_text"].apply(lambda s: sum(1 for c in s if ord(c) < 128) / max(len(s), 1))
    has_en = out["review_text"].apply(lambda s: bool(ENGLISH_COMMON.search(s)))
    out = out[(ascii_ratio >= 0.90) & has_en].copy()

    # Stable key unaffected by ignore_index=True
    out = out.reset_index(drop=True)
    out["record_key"] = [f"{cfg['app_name']}_{i:07d}" for i in range(len(out))]

    cats_info = out.apply(lambda r: assign_feedback_category(r["review_text"], r["rating"]), axis=1)
    out["reference_category"] = [c[0] for c in cats_info]
    out["pattern_matches"] = [c[1] for c in cats_info]
    out["label_source"] = [c[2] for c in cats_info]

    sampled_parts = []
    targets = {"Bug_Report": 1400, "Feature_Request": 1300, "General_Complaint": 1300}

    for cat, n_target in targets.items():
        sub = out[out["reference_category"] == cat].copy()
        sub["rand"] = np.random.uniform(0, 1, size=len(sub))
        sub["priority"] = (sub["pattern_matches"] > 0).astype(int) * 2 + (sub["thumbs_up"] > 0).astype(int) + sub["rand"]
        sub = sub.sort_values("priority", ascending=False)
        take = min(len(sub), n_target)
        sampled_parts.append(sub.iloc[:take])

    combined = pd.concat(sampled_parts, ignore_index=True)

    # Fix Uber index bug using record_key
    if len(combined) < target_per_app:
        used_keys = set(combined["record_key"])
        remaining_pool = out[~out["record_key"].isin(used_keys)]
        extra_needed = min(target_per_app - len(combined), len(remaining_pool))
        if extra_needed > 0:
            combined = pd.concat(
                [combined, remaining_pool.sample(n=extra_needed, random_state=RANDOM_SEED)],
                ignore_index=True
            )

    seen_global_norm_texts.update(combined["norm_text"].tolist())

    combined = combined.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    combined["app_name"] = cfg["app_name"]
    combined["app_category"] = cfg["category"]
    combined["kaggle_source"] = cfg["kaggle_ref"]
    combined["clean_text_masked"] = combined["review_text"].apply(mask_app_names)

    cols = [
        "app_name", "app_category", "review_text", "norm_text", "clean_text_masked",
        "rating", "thumbs_up", "word_count", "review_date",
        "reference_category", "pattern_matches", "label_source", "kaggle_source"
    ]
    print(f"  [{cfg['app_name']}] Sampled {len(combined)} unique reviews | label_source: {combined['label_source'].value_counts().to_dict()}")
    return combined[cols]

if __name__ == "__main__":
    run_step1_unit_tests()

    print("\n=== STEP 2: BUILDING CLEAN DATASET & FROZEN TRAIN / VAL / TEST SPLITS ===")
    seen_global_norm_texts = set()
    all_dfs = []
    for cfg in APP_CONFIGS:
        df_app = load_and_sample_app(cfg, seen_global_norm_texts, target_per_app=4000)
        all_dfs.append(df_app)

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df = full_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    full_df.insert(0, "id", [f"REV_{i+1:05d}" for i in range(len(full_df))])
    full_df["review_id"] = full_df["id"]

    # Stratified split across app_name x reference_category (70% Train / 15% Validation / 15% Test)
    full_df["strat_key"] = full_df["app_name"] + "_" + full_df["reference_category"]
    test_indices = []
    val_indices = []

    for _, grp in full_df.groupby("strat_key"):
        n_total = len(grp)
        n_test = int(round(n_total * 0.15))
        n_val = int(round(n_total * 0.15))
        shuffled_idx = grp.sample(frac=1.0, random_state=RANDOM_SEED).index.tolist()
        test_indices.extend(shuffled_idx[:n_test])
        val_indices.extend(shuffled_idx[n_test:n_test + n_val])

    full_df["split"] = "train"
    full_df.loc[val_indices, "split"] = "val"
    full_df.loc[test_indices, "split"] = "test"
    full_df = full_df.drop(columns=["strat_key"])

    train = full_df[full_df["split"] == "train"].reset_index(drop=True)
    val = full_df[full_df["split"] == "val"].reset_index(drop=True)
    test = full_df[full_df["split"] == "test"].reset_index(drop=True)

    # Required hard assertions
    assert len(set(train.id) & set(test.id)) == 0, "Train-Test ID overlap!"
    assert len(set(train.norm_text) & set(test.norm_text)) == 0, "Train-Test norm_text overlap!"
    assert len(set(train.id) & set(val.id)) == 0, "Train-Val ID overlap!"
    assert len(set(val.id) & set(test.id)) == 0, "Val-Test ID overlap!"
    assert len(set(train.norm_text) & set(val.norm_text)) == 0, "Train-Val norm_text overlap!"
    assert len(set(val.norm_text) & set(test.norm_text)) == 0, "Val-Test norm_text overlap!"
    print("  [PASS] All ID and norm_text overlap assertions passed (overlap = 0 across Train, Val, and Test).")

    # Freeze split ID files in data/splits/
    train[["id"]].to_csv(os.path.join(SPLITS_DIR, "train_ids.csv"), index=False)
    val[["id"]].to_csv(os.path.join(SPLITS_DIR, "val_ids.csv"), index=False)
    test[["id"]].to_csv(os.path.join(SPLITS_DIR, "test_ids.csv"), index=False)

    # Save dataset CSVs
    full_df.to_csv(os.path.join(OUT_DIR, "multi_app_reviews_36k.csv"), index=False, encoding="utf-8")
    train.to_csv(os.path.join(OUT_DIR, "multi_app_train.csv"), index=False, encoding="utf-8")
    val.to_csv(os.path.join(OUT_DIR, "multi_app_val.csv"), index=False, encoding="utf-8")
    test.to_csv(os.path.join(OUT_DIR, "multi_app_heldout_test.csv"), index=False, encoding="utf-8")

    print("\n=== LABEL_SOURCE DISTRIBUTION ===")
    print("  Old Test Set (5,399) distribution: single_rule=4320, multi_rule=459, star_only=620")
    print(f"  New Train Set ({len(train)}): {train['label_source'].value_counts().to_dict()}")
    print(f"  New Val Set   ({len(val)}): {val['label_source'].value_counts().to_dict()}")
    print(f"  New Test Set  ({len(test)}): {test['label_source'].value_counts().to_dict()}")

    summary = {
        "total_reviews": len(full_df),
        "train_reviews": len(train),
        "val_reviews": len(val),
        "test_reviews": len(test),
        "train_test_id_overlap": len(set(train.id) & set(test.id)),
        "train_test_norm_text_overlap": len(set(train.norm_text) & set(test.norm_text)),
        "train_val_id_overlap": len(set(train.id) & set(val.id)),
        "train_val_norm_text_overlap": len(set(train.norm_text) & set(val.norm_text)),
        "val_test_id_overlap": len(set(val.id) & set(test.id)),
        "val_test_norm_text_overlap": len(set(val.norm_text) & set(test.norm_text)),
        "label_source_train": train["label_source"].value_counts().to_dict(),
        "label_source_val": val["label_source"].value_counts().to_dict(),
        "label_source_test": test["label_source"].value_counts().to_dict(),
        "categories_train": train["reference_category"].value_counts().to_dict(),
        "categories_val": val["reference_category"].value_counts().to_dict(),
        "categories_test": test["reference_category"].value_counts().to_dict()
    }
    with open(os.path.join(OUT_DIR, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
