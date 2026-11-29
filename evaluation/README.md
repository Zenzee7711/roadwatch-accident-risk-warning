# Evaluation results

Full-system results on 4 hours of MFU CCTV (8 clips, 3 cameras), made by `system/evaluate.py`. A person checked every registered event as Agree / Disagree / Unsure.

| Folder | ML model |
|---|---|
| `random-oversampling/` | LightGBM + Random Oversampling |
| `smote/` | LightGBM + SMOTE |

Each folder has `summary.json`, `evaluation_by_clip.csv`, `evaluation_by_class.csv` and `progress3_report.html`. Open the HTML file in a browser to see the report. Snapshots and video clips are not included (PDPA).
