import os
import glob
import shutil
import json
import kagglehub
import pandas as pd

OUT_RAW_DIR = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal/data/raw"
os.makedirs(OUT_RAW_DIR, exist_ok=True)

# Complete list of the 9 Kaggle datasets used in build_multi_app_dataset.py
DATASETS_TO_DOWNLOAD = [
    ("Spotify", "mfaaris/spotify-app-reviews-2022", "Music & Audio", "spotify_raw.csv"),
    ("Instagram", "saloni1712/instagram-play-store-reviews", "Social Media", "instagram_raw.csv"),
    ("Netflix", "ashishkumarak/netflix-reviews-playstore-daily-updated", "Entertainment & Video", "netflix_raw.csv"),
    ("Uber", "kanchana1990/uber-customer-reviews-dataset-2024", "Travel & Mobility", "uber_raw.csv"),
    ("TikTok", "shivkumarganesh/tiktok-google-play-store-review", "Social Media", "tiktok_raw.csv"),
    ("ChatGPT", "ahmadseloabadi/chatgpt-reviews-from-google-play-store", "AI & Productivity", "chatgpt_raw.csv"),
    ("Telegram", "ahmadseloabadi/telegram-app-reviews-from-google-play", "Communication", "telegram_scrapped_Telegram_EN.csv"),
    ("WhatsApp", "ahmadseloabadi/whatsapp-app-reviews-from-google-play-store", "Communication", "whatsapp_scrapped_WhatsApp Messenger_EN.csv"),
    ("Reddit", "ahmadseloabadi/reddit-app-review-from-google-play-store", "Social Media & Communities", "reddit_scrapped_Reddit_EN.csv"),
]

if __name__ == "__main__":
    manifest = {}
    for app_name, ref, category, target_filename in DATASETS_TO_DOWNLOAD:
        target_path = os.path.join(OUT_RAW_DIR, target_filename)
        if os.path.exists(target_path) and os.path.getsize(target_path) > 10000:
            print(f"[{app_name}] Already present locally: {target_path}")
            manifest[app_name] = {
                "csv_path": target_path,
                "kaggle_ref": ref,
                "url": f"https://www.kaggle.com/datasets/{ref}",
                "category": category
            }
            continue

        try:
            print(f"Downloading {app_name} from Kaggle ({ref})...")
            path = kagglehub.dataset_download(ref)
            csv_files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
            en_csvs = [c for c in csv_files if not c.endswith("_ID.csv")]
            chosen = en_csvs[0] if en_csvs else csv_files[0]
            shutil.copyfile(chosen, target_path)
            print(f"  SUCCESS: {chosen} -> {target_path}")
            manifest[app_name] = {
                "csv_path": target_path,
                "kaggle_ref": ref,
                "url": f"https://www.kaggle.com/datasets/{ref}",
                "category": category
            }
        except Exception as e:
            print(f"  FAILED {app_name} ({ref}): {e}")

    with open(os.path.join(OUT_RAW_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Manifest updated at data/raw/manifest.json")
