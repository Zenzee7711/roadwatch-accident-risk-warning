# ML training

Two versions of the same LightGBM risk-type model. They use the same data split, features and settings. Only the way the rare classes are balanced is different.

| Folder | Balancing | Test macro recall | Test accuracy |
|---|---|---|---|
| `lightgbm-smote/` | SMOTE | 0.72 | 0.85 |
| `lightgbm-random-oversampling/` | Random Oversampling | 0.76 | 0.78 |

**Input:** 10 features: hour (sin/cos), weekend, motorcycle count, light and heavy vehicle counts, pedestrian present, province, weather and road type.
**Output:** one of 5 risk types: Head-on, Pedestrian, Rear-end, Run-off-road, Side-impact/Intersection.

## Run the notebooks

Install the Python packages from `system/requirements.txt`, then run the notebooks in order. Paths are relative, so run each notebook from its own folder.

| Step | Notebook | Writes |
|---|---|---|
| 1 | `step1_split_data` | `data/road_accident.train.csv`, `.test.csv` (80/20, stratified, seed 42) |
| 2 | `step2_data_preprocessing` | `data/features.*.csv` |
| 3 | `step3_train_and_validate_model` | `model/best_pipeline.pkl`, `config.json`, `label_encoder.pkl` |
| 4 | `step4_evaluate_result` | `results/` (metrics, classification report, confusion matrix) |

In `lightgbm-smote/`, step 1 sits in the folder itself and steps 2–4 are in `model1_lightgbm/`. Its step 3 also compares 4 models (Logistic Regression, Random Forest, LightGBM, CatBoost) with 4 balancing options. The results are in `model1_lightgbm/results/model_comparison.csv`, `all_reports/` and `all_confusion_matrices/`.

`data/road_accident.csv` is the cleaned version of the raw dataset in [`../dataset`](../dataset).
