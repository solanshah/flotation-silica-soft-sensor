## Project overview
This repository contains Stage 2 (ML modelling, optimisation and Python script
execution) of an end-to-end ML project in chemical engineering. The goal is a soft
sensor that predicts the silica impurity (% SiO2) in the iron concentrate of a
reverse cationic froth flotation plant from online process variables, optionally
using the last hourly lab assay.

Dataset: "Quality Prediction in a Mining Process" (Kaggle). The raw CSV is not
included because of its size (about 183 MB). Download it and place
MiningProcess_Flotation_Plant_Database.csv next to the scripts. The script
preprocesses it automatically.

Run: pip install -r requirements.txt, then python stage2_pipeline.py
# flotation-silica-soft-sensor
Stage 2: ML soft sensor predicting % silica in iron ore froth flotation concentrate. Hourly preprocessing, label-quality screening, time-series split, tuned RF/GB vs MLR baseline, and a 20-model benchmark (XGBoost, LightGBM, CatBoost, etc.). Python / scikit-learn.
