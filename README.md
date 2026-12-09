# CMP4507 Text Mining Term Project — Final Submission Package

**Title:** Automated Bug Report, Feature Request, and Complaint Detection from Multi-App Mobile Reviews: Lexical vs. Semantic Clustering with Blind Human Validation  
**Team:** Bersun Üstüner (2202397), Ege Erel (2202582), Tuba Sude Şahin (2201934), Zeynep Rana Seçen (2202889)  
**Date:** 2 December 2026

## Package Contents
- `CMP4507_Final_Report.pdf` & `.docx` — Final research paper (7 pages, <= 8-page limit, including Contribution Statement).
- `Student_AI_Declaration_Form.pdf` & `.docx` — Student AI Declaration Form ready for signatures.
- `CMP4507_Presentation.pdf` — 10-slide 16:9 presentation deck (8 minutes = 2 min/member).
- `CMP4507_Presentation_Script_and_QA.md` — Speaker timing plan and 3-minute Q&A guide.
- `code/` — All clean, active Python scripts for dataset curation, preprocessing, clustering, supervised reference, ablations, tables/figures, human agreement & evaluation, and report generation.
- `data/splits/` — Frozen 70/15/15 stratified split IDs (`train_ids.csv`, `val_ids.csv`, `test_ids.csv`).
- `outputs/clean_run_20261130/` — Frozen predictions, `FROZEN_HASHES.txt` (SHA-256), ablation CSVs, sampling audit, tables, confusion matrix, and figures.
- `human_eval/` — Blind 4-annotator Excel files (`annotator_A..D.xlsx`, `pilot_A..D.xlsx`), adjudication (`disagreements.csv`), agreement report (`agreement_summary.json`), and human benchmark results (`models_vs_human_results.csv`).

## Reproduction Order
1. `python code/download_app_datasets.py` (downloads 9 Kaggle Google Play Store archives)
2. `python code/build_multi_app_dataset.py` (builds 36,000-review deduplicated dataset & frozen splits)
3. `python code/phase1_preprocessing.py` (Track A lexical & Track B semantic preprocessing)
4. `python code/train_clustering_models.py` (trains 5 clustering models across seeds 13, 42, 2026)
5. `python code/train_supervised_lr.py` (trains isolated Supervised LR reference)
6. `python code/ablation_kmeans15.py` and `python code/run_representation_and_sampling_audit.py`
7. `python code/make_tables.py` and `python code/make_figures_and_errors.py`
8. `python code/human_eval/agreement.py` and `python code/human_eval/evaluate_vs_human.py`
