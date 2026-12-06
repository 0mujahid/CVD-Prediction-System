from __future__ import annotations

import os
import sys
import json
import sqlite3
import secrets
from collections import UserList
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / ".vendor"
if VENDOR_DIR.is_dir():
    sys.path.insert(0, str(VENDOR_DIR))

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, session

MODEL_PATH = Path(os.environ.get("CVD_MODEL_PATH", BASE_DIR / "models" / "CVD_Risk_Classification_Model_Advanced.pkl"))
INSTANCE_DIR = Path(os.environ.get("CVD_INSTANCE_DIR", BASE_DIR / "instance"))
DATABASE_PATH = Path(os.environ.get("CVD_DATABASE_PATH", INSTANCE_DIR / "cvd_records.sqlite3"))

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(days=30),
)


def get_secret_key() -> str:
    configured = os.environ.get("SECRET_KEY")
    if configured:
        return configured
    INSTANCE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    secret_path = INSTANCE_DIR / "session_secret"
    if not secret_path.exists():
        try:
            descriptor = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
                secret_file.write(secrets.token_hex(32))
    secret_path.chmod(0o600)
    return secret_path.read_text(encoding="utf-8").strip()


app.secret_key = get_secret_key()


def open_database() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    DATABASE_PATH.chmod(0o600)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """CREATE TABLE IF NOT EXISTS cvd_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            values_json TEXT NOT NULL,
            prediction TEXT NOT NULL,
            probabilities_json TEXT NOT NULL
        )"""
    )
    connection.execute("CREATE INDEX IF NOT EXISTS cvd_records_owner_id ON cvd_records(owner_id, id DESC)")
    return connection


def browser_owner_id() -> str:
    session.permanent = True
    if "owner_id" not in session:
        session["owner_id"] = uuid4().hex
    return session["owner_id"]

NUMERIC_FIELDS = {
    "Age": ("age", 18, 120),
    "Weight (kg)": ("weight_kg", 20, 400),
    "Height (m)": ("height_m", 0.8, 2.5),
    "Abdominal Circumference (cm)": ("waist_cm", 30, 250),
    "Total Cholesterol (mg/dL)": ("cholesterol", 50, 700),
    "HDL (mg/dL)": ("hdl", 5, 200),
    "Fasting Blood Sugar (mg/dL)": ("glucose", 20, 800),
    "Systolic_BP": ("systolic", 50, 300),
    "Diastolic_BP": ("diastolic", 30, 200),
}
CATEGORICAL_FIELDS = {
    "Sex": "sex",
    "Smoking Status": "smoking",
    "Diabetes Status": "diabetes",
    "Physical Activity Level": "activity",
    "Family History of CVD": "family_history",
}
CATEGORICAL_CHOICES = {
    "Sex": {"F", "M"},
    "Smoking Status": {"N", "Y"},
    "Diabetes Status": {"N", "Y"},
    "Physical Activity Level": {"Low", "Moderate", "High"},
    "Family History of CVD": {"N", "Y"},
}
_MODEL_CACHE = None


def get_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    # scikit-learn 1.7 removed a private list class written into 1.6.1
    # ColumnTransformer pickles. UserList preserves the list behavior needed by
    # this model when loading in 1.7; requirements.txt pins the original version.
    import sklearn.compose._column_transformer as column_transformer
    if not hasattr(column_transformer, "_RemainderColsList"):
        column_transformer._RemainderColsList = UserList

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    _MODEL_CACHE = joblib.load(MODEL_PATH)
    return _MODEL_CACHE


def make_model_input(payload: dict[str, Any]) -> pd.DataFrame:
    row: dict[str, Any] = {}
    for model_name, (form_name, low, high) in NUMERIC_FIELDS.items():
        raw = payload.get(form_name)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Please enter {model_name.lower()}.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{model_name} must be a number.") from None
        if not low <= value <= high:
            raise ValueError(f"{model_name} must be between {low} and {high}.")
        row[model_name] = value

    if row["Diastolic_BP"] >= row["Systolic_BP"]:
        raise ValueError("Systolic blood pressure must be higher than diastolic blood pressure.")

    for model_name, form_name in CATEGORICAL_FIELDS.items():
        value = str(payload.get(form_name, "")).strip()
        if value not in CATEGORICAL_CHOICES[model_name]:
            raise ValueError(f"Select a valid {model_name.lower()} value.")
        row[model_name] = value

    height = row["Height (m)"]
    systolic = row["Systolic_BP"]
    diastolic = row["Diastolic_BP"]
    waist = row["Abdominal Circumference (cm)"]
    row["BMI_Calculated"] = row["Weight (kg)"] / (height * height)
    row["Waist_Height_Ratio_Calculated"] = waist / (height * 100)
    row["Pulse_Pressure"] = systolic - diastolic
    row["Mean_Arterial_Pressure"] = diastolic + (systolic - diastolic) / 3

    # Preserve the exact column sequence recorded by the fitted pipeline.
    feature_order = [
        "Sex", "Age", "Weight (kg)", "Height (m)",
        "Abdominal Circumference (cm)", "Total Cholesterol (mg/dL)",
        "HDL (mg/dL)", "Fasting Blood Sugar (mg/dL)", "Smoking Status",
        "Diabetes Status", "Physical Activity Level", "Family History of CVD",
        "Systolic_BP", "Diastolic_BP", "BMI_Calculated",
        "Waist_Height_Ratio_Calculated", "Pulse_Pressure", "Mean_Arterial_Pressure",
    ]
    return pd.DataFrame([[row[column] for column in feature_order]], columns=feature_order)


def result_for(payload: dict[str, Any], features: pd.DataFrame | None = None) -> dict[str, Any]:
    bundle = get_model()
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    features = features if features is not None else make_model_input(payload)
    encoded_prediction = model.predict(features)[0]
    prediction = label_encoder.inverse_transform([int(encoded_prediction)])[0]
    result: dict[str, Any] = {"prediction": str(prediction)}

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        encoded_classes = getattr(model, "classes_", range(len(probabilities)))
        result["probabilities"] = [
            {
                "label": str(label_encoder.inverse_transform([int(encoded_class)])[0]),
                "percent": round(float(probability) * 100, 1),
            }
            for encoded_class, probability in zip(encoded_classes, probabilities)
        ]
    return result


def save_record(owner_id: str, features: pd.DataFrame, result: dict[str, Any]) -> dict[str, Any]:
    row = features.iloc[0].to_dict()
    values = {key: value.item() if hasattr(value, "item") else value for key, value in row.items()}
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    connection = open_database()
    try:
        cursor = connection.execute(
            "INSERT INTO cvd_records (owner_id, created_at, values_json, prediction, probabilities_json) VALUES (?, ?, ?, ?, ?)",
            (owner_id, created_at, json.dumps(values), result["prediction"], json.dumps(result.get("probabilities", []))),
        )
        connection.commit()
        return {"id": cursor.lastrowid, "created_at": created_at}
    finally:
        connection.close()


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/records")
def records():
    connection = open_database()
    try:
        rows = connection.execute(
            "SELECT id, created_at, values_json, prediction, probabilities_json FROM cvd_records WHERE owner_id = ? ORDER BY id DESC LIMIT 25",
            (browser_owner_id(),),
        ).fetchall()
        return jsonify([
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "values": json.loads(row["values_json"]),
                "prediction": row["prediction"],
                "probabilities": json.loads(row["probabilities_json"]),
            }
            for row in rows
        ])
    finally:
        connection.close()


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    payload = payload or {}
    try:
        features = make_model_input(payload)
        result = result_for(payload, features)
        saved = save_record(browser_owner_id(), features, result)
        result.update({"record_id": saved["id"], "created_at": saved["created_at"]})
        return jsonify(result)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except FileNotFoundError as error:
        app.logger.exception("CVD model file is missing")
        return jsonify({"error": str(error)}), 500
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "The model could not make a prediction. Check the setup instructions and server log."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
