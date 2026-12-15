# Silica Soft Sensor for an Iron Ore Froth Flotation Plant (Stage 3)

Interactive Streamlit dashboard (Plotly charts): process introduction and system boundary, unit-labelled inputs,
live prediction of % SiO2 in the concentrate (Model A: process sensors only, Model B: + last lab assay) with a gauge,
what-if sensitivity, and engineering analysis (parity, residuals, importance, sensitivity, Stage 1 hypothesis check,
25-model comparison, lab-assay decay, data quality).

Authors: Abdul Rehman (2023-CH-258), Solan Shah (2023-CH-274)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`
Data: "Quality Prediction in a Mining Process" (Kaggle); the preprocessed hourly table is `hourly_data.csv`.
Main file: `app.py`. Models are retrained from `hourly_data.csv` with the settings in `model_config.json` at start-up.
