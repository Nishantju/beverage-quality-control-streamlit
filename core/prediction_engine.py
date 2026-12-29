"""Inference layer preserving the original Flask prediction sequence."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

@st.cache_resource(show_spinner="Loading trained beverage models...")
def load_beverage_artifacts(beverage: str):
    artifacts = {
        "logistic": joblib.load(MODEL_DIR / f"{beverage}_logistic_model.pkl"),
        "svm": joblib.load(MODEL_DIR / f"{beverage}_svm_model.pkl"),
        "naive": joblib.load(MODEL_DIR / f"{beverage}_naive_bayes_model.pkl"),
        "scaler": joblib.load(MODEL_DIR / f"{beverage}_scaler.pkl"),
        "encoder": joblib.load(MODEL_DIR / f"{beverage}_encoder.pkl"),
    }
    if beverage == "orange":
        artifacts["categorical_encoders"] = joblib.load(MODEL_DIR / "orange_categorical_encoders.pkl")
    return artifacts


def orange_quality_grade(score):
    grades = {
        5.0: "🏆 Premium", 4.5: "⭐ Excellent", 4.0: "🟢 Very Good",
        3.5: "🟢 Good", 3.0: "🟡 Average", 2.5: "🟠 Below Average",
        2.0: "🔶 Poor",
    }
    return grades.get(float(score), "🔴 Very Poor")


def predict(beverage: str, values: dict, input_fields: list[str]) -> dict:
    artifacts = load_beverage_artifacts(beverage)
    categorical_encoders = artifacts.get("categorical_encoders")
    feature_values = []
    for field in input_fields:
        value = values[field]
        if categorical_encoders and field in categorical_encoders:
            value = categorical_encoders[field].transform([value])[0]
        feature_values.append(float(value))

    model_input = artifacts["scaler"].transform(np.asarray([feature_values], dtype=float))
    outputs = {}
    for key, model_key in (("logistic", "logistic"), ("svm", "svm"), ("naive", "naive")):
        model = artifacts[model_key]
        encoded_prediction = model.predict(model_input)
        confidence = float(model.predict_proba(model_input).max() * 100)
        label = artifacts["encoder"].inverse_transform(encoded_prediction)[0]
        if beverage == "orange":
            label = f"{orange_quality_grade(label)} ({label}/5)"
        else:
            label = str(label).upper()
        outputs[f"{key}_quality"] = label
        outputs[f"{key}_confidence"] = round(confidence, 2)
    return outputs
