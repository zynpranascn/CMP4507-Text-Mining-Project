import os
import re
import json
import pandas as pd
import numpy as np

DATA_DIR = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal/data"
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
RESULTS_DIR = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

STOP_WORDS = set([
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
    "app", "apps", "application", "whatsapp", "spotify", "instagram", "insta", "netflix",
    "tiktok", "tik", "tok", "uber", "chatgpt", "chat", "gpt", "openai", "telegram", "reddit",
    "google", "play", "store", "phone", "mobile", "android", "device", "use", "using", "used",
    "user", "users", "even", "also", "get", "got", "getting", "make", "made", "one", "really",
    "much", "many", "still", "since", "every", "time", "day", "days", "way", "thing", "things",
    "like", "good", "great", "nice", "best", "love", "well", "ever", "always", "never"
])

DOMAIN_LEMMA_MAP = {
    "crashes": "crash", "crashed": "crash", "crashing": "crash",
    "freezes": "freeze", "freezing": "freeze", "froze": "freeze", "frozen": "freeze",
    "bugs": "bug", "buggy": "bug",
    "glitches": "glitch", "glitchy": "glitch", "glitching": "glitch",
    "errors": "error",
    "lags": "lag", "lagging": "lag", "laggy": "lag",
    "stops": "stop", "stopped": "stop", "stopping": "stop",
    "closes": "close", "closed": "close", "closing": "close",
    "loads": "load", "loading": "load", "loaded": "load",
    "opens": "open", "opening": "open", "opened": "open",
    "works": "work", "working": "work", "worked": "work",
    "updates": "update", "updated": "update", "updating": "update",
    "notifications": "notification",
    "messages": "message", "messaging": "message",
    "videos": "video", "songs": "song", "playlists": "playlist",
    "features": "feature", "options": "option", "buttons": "button",
    "settings": "setting", "changes": "change", "changed": "change", "changing": "change",
    "adding": "add", "added": "add", "adds": "add",
    "requests": "request", "requested": "request", "requesting": "request",
    "ads": "ad", "advertisements": "ad", "advertisement": "ad", "adverts": "ad",
    "subscriptions": "subscription", "subscribed": "subscription", "subscribing": "subscription",
    "prices": "price", "priced": "price", "pricing": "price",
    "payments": "payment", "paying": "pay", "paid": "pay", "pays": "pay",
    "accounts": "account", "banned": "ban", "banning": "ban",
    "drivers": "driver", "rides": "ride", "movies": "movie", "shows": "show",
    "channels": "channel", "posts": "post", "stories": "story", "reels": "reel",
    "downloads": "download", "downloading": "download", "downloaded": "download",
    "connections": "connection", "connecting": "connect", "connected": "connect",
    "logins": "login", "logged": "login", "logging": "login",
    "issues": "issue", "problems": "problem", "fixes": "fix", "fixed": "fix", "fixing": "fix"
}

APP_NAME_PATTERN = re.compile(
    r"\b(whatsapp|spotify|instagram|insta|netflix|tiktok|tik\s+tok|uber|chatgpt|chat\s+gpt|openai|telegram|reddit)\b",
    re.IGNORECASE
)

def lemmatize_token(tok):
    if tok in DOMAIN_LEMMA_MAP:
        return DOMAIN_LEMMA_MAP[tok]
    if len(tok) > 5 and tok.endswith("ing"):
        base = tok[:-3]
        if base in DOMAIN_LEMMA_MAP:
            return DOMAIN_LEMMA_MAP[base]
        return base
    if len(tok) > 4 and tok.endswith("ed"):
        base = tok[:-2]
        if base in DOMAIN_LEMMA_MAP:
            return DOMAIN_LEMMA_MAP[base]
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes", "zes")):
        return tok[:-1]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok

def preprocess_track_a_lexical(text):
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"\b(doesn'?t|don'?t|can'?t|won'?t|isn'?t|aren'?t|didn'?t)\s+(work\w*|open\w*|load\w*|play\w*|connect\w*|login|log\s+in)\b",
               r"not_\2", t)
    t = re.sub(r"\bnot\s+(work\w*|open\w*|load\w*|play\w*|connect\w*)\b", r"not_\1", t)
    t = re.sub(r"\bplease\s+add\b", "please_add", t)
    t = re.sub(r"\bbring\s+back\b", "bring_back", t)
    t = re.sub(r"\bdark\s+mode\b", "dark_mode", t)
    t = re.sub(r"\btoo\s+many\s+ads?\b", "too_many_ad", t)
    t = re.sub(r"\bcustomer\s+(service|support)\b", "customer_support", t)

    t = re.sub(r"[^a-z_]+", " ", t)
    tokens = []
    for raw_tok in t.split():
        if "_" in raw_tok:
            parts = [lemmatize_token(p) for p in raw_tok.split("_") if p]
            tokens.append("_".join(parts))
            continue
        if len(raw_tok) < 3 or raw_tok in STOP_WORDS:
            continue
        lem = lemmatize_token(raw_tok)
        if len(lem) >= 3 and lem not in STOP_WORDS:
            tokens.append(lem)
    return " ".join(tokens)

def preprocess_track_b_semantic(text):
    t = str(text)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = APP_NAME_PATTERN.sub("the app", t)
    t = re.sub(r"([!?.]){2,}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

if __name__ == "__main__":
    print("Running Phase 1: Dual-Track Preprocessing on frozen splits (data/splits/*.csv)...")
    full_path = os.path.join(DATA_DIR, "multi_app_reviews_36k.csv")
    full_df = pd.read_csv(full_path)

    full_df["track_a_lexical"] = full_df["review_text"].apply(preprocess_track_a_lexical).replace("", "general feedback issue")
    full_df["track_b_semantic"] = full_df["review_text"].apply(preprocess_track_b_semantic)
    full_df.to_csv(full_path, index=False, encoding="utf-8")

    # Slice strictly using frozen split ID files
    train_ids = set(pd.read_csv(os.path.join(SPLITS_DIR, "train_ids.csv"))["id"])
    val_ids = set(pd.read_csv(os.path.join(SPLITS_DIR, "val_ids.csv"))["id"])
    test_ids = set(pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))["id"])

    train_df = full_df[full_df["id"].isin(train_ids)].reset_index(drop=True)
    val_df = full_df[full_df["id"].isin(val_ids)].reset_index(drop=True)
    test_df = full_df[full_df["id"].isin(test_ids)].reset_index(drop=True)

    train_df.to_csv(os.path.join(DATA_DIR, "multi_app_train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(DATA_DIR, "multi_app_val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(DATA_DIR, "multi_app_heldout_test.csv"), index=False, encoding="utf-8")

    raw_vocab = len(set(" ".join(train_df["review_text"].str.lower()).split()))
    lex_vocab = len(set(" ".join(train_df["track_a_lexical"]).split()))

    report = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "raw_vocabulary_size": raw_vocab,
        "track_a_lexical_vocabulary_size": lex_vocab,
        "unique_word_reduction_pct": round((1 - lex_vocab / raw_vocab) * 100, 2)
    }
    with open(os.path.join(RESULTS_DIR, "phase1_preprocessing_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Phase 1 Complete:", json.dumps(report))
