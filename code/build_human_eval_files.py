import os
import hashlib
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = "C:/Users/ustun/.gemini/antigravity/scratch/cmp4507_proposal"
DATA_DIR = os.path.join(ROOT, "data")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OUT_RUN_DIR = os.path.join(ROOT, "outputs", "clean_run_20261130")
HUMAN_DIR = os.path.join(ROOT, "human_eval")
os.makedirs(HUMAN_DIR, exist_ok=True)

RANDOM_SEED = 2026

def balanced_app_sample(df_stratum, n_target, rng):
    """
    Samples n_target rows from df_stratum keeping the app distribution as balanced as possible.
    Uses round-robin selection across apps with shuffled pools per app.
    """
    app_pools = {}
    for app, grp in df_stratum.groupby("app"):
        shuffled = grp.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        app_pools[app] = list(shuffled.index)

    apps = sorted(app_pools.keys())
    selected_indices = []
    while len(selected_indices) < n_target:
        progressed = False
        # Shuffle app order each round so remainder is unbiased
        round_apps = list(apps)
        rng.shuffle(round_apps)
        for app in round_apps:
            if len(selected_indices) >= n_target:
                break
            if app_pools[app]:
                selected_indices.append(app_pools[app].pop(0))
                progressed = True
        if not progressed:
            break

    return df_stratum.loc[selected_indices].copy()

def write_blind_xlsx(filepath, items_df):
    """
    Creates an openpyxl workbook containing ONLY:
    item_id, text, primary_label, multi_intent, secondary_label, unsure, note
    with Excel dropdown DataValidation on primary_label, multi_intent, secondary_label, and unsure.
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Annotation"

    headers = [
        "item_id",
        "text",
        "primary_label",
        "multi_intent",
        "secondary_label",
        "unsure",
        "note"
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9")
    )

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, (_, row) in enumerate(items_df.iterrows(), start=2):
        ws.cell(row=r_idx, column=1, value=str(row["item_id"])).alignment = Alignment(horizontal="center", vertical="top")
        ws.cell(row=r_idx, column=2, value=str(row["text"])).alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        for c_idx in range(3, 8):
            ws.cell(row=r_idx, column=c_idx, value="").alignment = Alignment(horizontal="center", vertical="top")
        for c_idx in range(1, 8):
            ws.cell(row=r_idx, column=c_idx).border = thin_border
            ws.cell(row=r_idx, column=c_idx).font = Font(name="Calibri", size=10.5)

    n_rows = len(items_df) + 1
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 75
    ws.column_dimensions["C"].width = 22
    ws.column_dimensions["D"].width = 15
    ws.column_dimensions["E"].width = 22
    ws.column_dimensions["F"].width = 14
    ws.column_dimensions["G"].width = 30
    ws.freeze_panes = "A2"

    # Openpyxl Data Validations (dropdown lists)
    dv_primary = DataValidation(
        type="list",
        formula1='"Bug_Report,Feature_Request,General_Complaint,Out_of_scope"',
        allow_blank=True
    )
    dv_multi = DataValidation(
        type="list",
        formula1='"Evet,Hayır"',
        allow_blank=True
    )
    dv_secondary = DataValidation(
        type="list",
        formula1='"Bug_Report,Feature_Request,General_Complaint"',
        allow_blank=True
    )
    dv_unsure = DataValidation(
        type="list",
        formula1='"Evet,Hayır"',
        allow_blank=True
    )

    ws.add_data_validation(dv_primary)
    ws.add_data_validation(dv_multi)
    ws.add_data_validation(dv_secondary)
    ws.add_data_validation(dv_unsure)

    dv_primary.add(f"C2:C{n_rows}")
    dv_multi.add(f"D2:D{n_rows}")
    dv_secondary.add(f"E2:E{n_rows}")
    dv_unsure.add(f"F2:F{n_rows}")

    wb.save(filepath)

if __name__ == "__main__":
    print("=== SECTION 4: BUILDING BLIND HUMAN EVALUATION FILES (random_state=2026) ===")
    rng = np.random.default_rng(RANDOM_SEED)

    # Load strictly from frozen test_ids.csv + predictions.csv + lr_reference_predictions.csv
    test_ids_df = pd.read_csv(os.path.join(SPLITS_DIR, "test_ids.csv"))
    preds_df = pd.read_csv(os.path.join(OUT_RUN_DIR, "predictions.csv"))
    lr_df = pd.read_csv(os.path.join(OUT_RUN_DIR, "lr_reference_predictions.csv"))
    full_test_df = pd.read_csv(os.path.join(DATA_DIR, "multi_app_heldout_test.csv"))

    assert set(test_ids_df["id"]) == set(preds_df["id"]), "predictions.csv IDs do not match frozen test_ids.csv!"

    # Merge rating and LR predictions for the master key file
    merged = preds_df.merge(full_test_df[["id", "rating"]], on="id", how="left")
    lr_cols = [c for c in lr_df.columns if c.startswith("pred_lr_")]
    merged = merged.merge(lr_df[["id"] + lr_cols], on="id", how="left")

    # 1. Sample Main 200 reviews stratified by label_source: 120 single_rule, 40 multi_rule, 40 star_only
    strata_main = [("single_rule", 120), ("multi_rule", 40), ("star_only", 40)]
    main_parts = []
    for l_src, n_req in strata_main:
        pool = merged[merged["label_source"] == l_src]
        sampled = balanced_app_sample(pool, n_req, rng)
        main_parts.append(sampled)

    main_200 = pd.concat(main_parts, ignore_index=True)
    assert len(main_200) == 200 and main_200["id"].nunique() == 200

    # 2. Sample Disjoint 20-review Pilot Set: 8 single_rule, 6 multi_rule, 6 star_only
    remaining = merged[~merged["id"].isin(set(main_200["id"]))].copy()
    strata_pilot = [("single_rule", 8), ("multi_rule", 6), ("star_only", 6)]
    pilot_parts = []
    for l_src, n_req in strata_pilot:
        pool = remaining[remaining["label_source"] == l_src]
        sampled = balanced_app_sample(pool, n_req, rng)
        pilot_parts.append(sampled)

    pilot_20 = pd.concat(pilot_parts, ignore_index=True)
    assert len(pilot_20) == 20 and pilot_20["id"].nunique() == 20
    assert len(set(main_200["id"]) & set(pilot_20["id"])) == 0, "Main 200 and Pilot 20 overlap!"

    # 3. Assign pairs (AB, CD: 34 each; AC, BD, AD, BC: 33 each -> every annotator A, B, C, D gets exactly 100 items)
    pair_schedule = (["AB"] * 34) + (["CD"] * 34) + (["AC"] * 33) + (["BD"] * 33) + (["AD"] * 33) + (["BC"] * 33)
    # Shuffle main_200 before assigning H001..H200 and pair_schedule (stratified pair assignment across label_source)
    main_200 = main_200.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    rng.shuffle(pair_schedule)
    main_200["assigned_pair"] = pair_schedule
    main_200["item_id"] = [f"H{i+1:03d}" for i in range(len(main_200))]
    main_200["set_type"] = "main_200"

    pilot_20 = pilot_20.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    pilot_20["assigned_pair"] = "ABCD_PILOT"
    pilot_20["item_id"] = [f"P{i+1:02d}" for i in range(len(pilot_20))]
    pilot_20["set_type"] = "pilot_20"

    # 4. Write blind Excel files for Annotators A, B, C, D and Pilot A, B, C, D
    for annotator in ["A", "B", "C", "D"]:
        sub_ann = main_200[main_200["assigned_pair"].str.contains(annotator)].sort_values("item_id").reset_index(drop=True)
        ann_path = os.path.join(HUMAN_DIR, f"annotator_{annotator}.xlsx")
        write_blind_xlsx(ann_path, sub_ann[["item_id", "text"]])

        pilot_path = os.path.join(HUMAN_DIR, f"pilot_{annotator}.xlsx")
        write_blind_xlsx(pilot_path, pilot_20[["item_id", "text"]])
        print(f"  Created {ann_path} ({len(sub_ann)} items) and {pilot_path} ({len(pilot_20)} items)")

    # 5. Write Master Key File human_eval/_KEY_DO_NOT_OPEN.csv
    pred_cols = [c for c in merged.columns if c.startswith("pred_")]
    key_cols = ["item_id", "set_type", "assigned_pair", "id", "app", "rating", "label_auto", "label_source"] + pred_cols
    key_df = pd.concat([main_200[key_cols], pilot_20[key_cols]], ignore_index=True)
    key_path = os.path.join(HUMAN_DIR, "_KEY_DO_NOT_OPEN.csv")
    key_df.to_csv(key_path, index=False, encoding="utf-8")

    # 6. Compute SHA-256 hash of _KEY_DO_NOT_OPEN.csv and append to FROZEN_HASHES.txt
    key_hash = hashlib.sha256(open(key_path, "rb").read()).hexdigest()
    key_size = os.path.getsize(key_path)
    frozen_path = os.path.join(OUT_RUN_DIR, "FROZEN_HASHES.txt")
    with open(frozen_path, "r", encoding="utf-8") as f:
        existing_hashes = f.read()
    if "human_eval/_KEY_DO_NOT_OPEN.csv" not in existing_hashes:
        with open(frozen_path, "a", encoding="utf-8") as f:
            f.write(f"{key_hash}  human_eval/_KEY_DO_NOT_OPEN.csv  ({key_size} bytes)\n")
    print(f"  Saved {key_path} (SHA-256: {key_hash})")

    print("\n--- Main 200 Sample Distribution: label_source x app ---")
    ct_main = pd.crosstab(main_200["app"], main_200["label_source"], margins=True)
    print(ct_main)

    print("\n--- Pilot 20 Sample Distribution: label_source x app ---")
    ct_pilot = pd.crosstab(pilot_20["app"], pilot_20["label_source"], margins=True)
    print(ct_pilot)

    print("\n--- Pair Assignment Counts in Main 200 ---")
    print(main_200["assigned_pair"].value_counts().to_dict())
