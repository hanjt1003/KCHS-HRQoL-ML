# -*- coding: utf-8 -*-
"""
Export the final main model (Practical feature set, CatBoost) to a portable CatBoost file.

Run after step4_final_models.py. Produces:
  - models/CatBoost_main_Practical.cbm   : final model (CatBoost native format)
  - models/CatBoost_main_Practical_features.json : predictor names in the order the model expects

Usage (Python):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(); m.load_model("models/CatBoost_main_Practical.cbm")
    p = m.predict_proba(X[features])[:, 1]   # X: 0/1 dummy-coded predictors as in step4
"""
import os, json, pickle

BASE = "path/to/output/"                                   # same output folder as steps 3-7
SRC = BASE + "Step4_FinalModels/models/Practical__CatBoost.pkl"
DST_DIR = "models/"
os.makedirs(DST_DIR, exist_ok=True)

with open(SRC, "rb") as fh:
    res = pickle.load(fh)

model = res["model"]
model.save_model(DST_DIR + "CatBoost_main_Practical.cbm")

features = list(res.get("features") or model.feature_names_)
with open(DST_DIR + "CatBoost_main_Practical_features.json", "w", encoding="utf-8") as fh:
    json.dump(features, fh, indent=1)

print(f"Saved model with {len(features)} predictors to {DST_DIR}")
