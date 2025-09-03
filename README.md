# 119 Calls Prediction (Weather-based)

This repository contains the code and Colab notebook to train models and generate predictions for 119 call counts based on weather and category data.

## Quick Start (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR_USERNAME>/<YOUR_REPO>/blob/main/notebooks/119_calls_prediction_colab.ipynb)

1. Put the following CSV files into your Google Drive folder (e.g., `MyDrive/119data`):
   - `call119_train.csv`
   - `cat119_train.csv`
   - `test_call119.csv`
   - `test_cat119.csv`
2. Open the Colab notebook above.
3. Set `REPO_URL`, `REPO_DIR`, `USE_GDRIVE`, and `DRIVE_DATA_DIR` in the first cell.
4. Run all cells. Outputs will be saved under `results/`.

## Project Layout

```
.
├─ src/
│  ├─ main.py
│  ├─ A_data_preprocessing.py
│  ├─ B_data_visualization.py
│  ├─ C_data_EDA.py
│  ├─ D_coefficient.py
│  ├─ E_residual_analysis.py
│  ├─ F_mathCalculation.py
│  ├─ G_pipeline_summary.py
│  ├─ H_predict_ensemble.py
│  └─ models/
│     ├─ ridge_model.py
│     ├─ XGBoost_model.py
│     └─ RF_model.py
├─ results/                 # prediction CSVs will appear here
├─ model_ridge/             # artifacts saved during Ridge training
├─ model_xgboost/           # artifacts saved during XGBoost training
├─ model_rf/                # artifacts saved during RF training
├─ requirements.txt         # see `requirements_suggested.txt` if missing
└─ notebooks/
   └─ 119_calls_prediction_colab.ipynb
```

## Reproducibility

- Random seeds are set inside the training functions when available. For full determinism in Colab, consider fixing versions in `requirements.txt`.
- Data paths are hard-coded inside `src/main.py`. The Colab notebook creates the expected folders, but a cleaner approach is to refactor to configurable paths.

## License

Choose a license and include it here.
