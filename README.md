# Silica Soft Sensor for an Iron Ore Froth Flotation Plant (Stage 3)

Interactive Streamlit dashboard with an Obsidian-style dark theme: animated process diagram, unit-labelled inputs,
live prediction of % SiO2 in the concentrate (Model A: process sensors only, Model B: + last lab assay), what-if
sensitivity, and engineering analysis (parity, residuals, importance, Stage 1 hypothesis check, 25-model comparison,
lab-assay decay, data quality).

Authors: Abdul Rehman (2023-CH-258), Solan Shah (2023-CH-274)

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`
Files: `app.py` (main), `app_charts.py` (Plotly charts), `ui.py` (theme and animations), `flotation_core.py` (models),
`hourly_data.csv`, `model_config.json`, `assets/`, `.streamlit/config.toml` (theme).
Data: "Quality Prediction in a Mining Process" (Kaggle).
