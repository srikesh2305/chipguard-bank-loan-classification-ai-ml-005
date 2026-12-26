"""
CHIPGUARD Flask web app - batch personal-loan acceptance scoring.
Run from the Source_Code folder:  python src/app.py
Then open http://127.0.0.1:5000
Upload CSV -> predictions with probability -> download CSV / HTML / text report.
"""
import io
import secrets
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, abort, render_template, request, send_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import normalise_columns, prepare_features

ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__, template_folder=str(ROOT / "templates"))

MODEL_FILES = {"lasso": "lasso_pipeline.joblib", "ridge": "ridge_pipeline.joblib"}
MODEL_NAMES = {"lasso": "Lasso (L1)", "ridge": "Ridge (L2)"}
_models = {}
_downloads = {}  # token -> {kind: (filename, bytes, mimetype)}


def get_model(key):
    if key not in _models:
        _models[key] = joblib.load(ROOT / "models" / MODEL_FILES[key])
    return _models[key]


def priority(prob):
    return "High" if prob >= 0.70 else ("Medium" if prob >= 0.50 else "Low")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    upload = request.files.get("file")
    model_key = request.form.get("model", "ridge")
    if upload is None or upload.filename == "":
        return render_template("index.html", error="Please choose a CSV file."), 400
    if model_key not in MODEL_FILES:
        return render_template("index.html", error="Unknown model."), 400
    try:
        raw = pd.read_csv(upload.stream)
        features = prepare_features(raw)
        if features.isnull().any().any():
            raise ValueError("Uploaded CSV contains missing/non-numeric values.")
    except Exception as exc:  # show a friendly error, never crash
        return render_template("index.html", error=f"Could not score file: {exc}"), 400

    model = get_model(model_key)
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    out = normalise_columns(raw).copy()
    out["Loan_Acceptance_Probability"] = probabilities.round(4)
    out["Predicted_Personal_Loan"] = predictions
    out["Campaign_Priority"] = [priority(p) for p in probabilities]
    out = out.sort_values("Loan_Acceptance_Probability", ascending=False)

    summary = {
        "total": int(len(out)),
        "predicted_yes": int(predictions.sum()),
        "high_priority": int((probabilities >= 0.70).sum()),
        "mean_probability": round(float(probabilities.mean()), 3),
    }
    model_name = MODEL_NAMES[model_key]
    token = secrets.token_urlsafe(12)
    html_report = (
        f"<html><head><title>CHIPGUARD Report</title></head><body>"
        f"<h1>CHIPGUARD Batch Prediction Report</h1><p>Model: {model_name}</p>"
        f"<p>Customers scored: {summary['total']} | Predicted to accept: "
        f"{summary['predicted_yes']} | High priority (&gt;=0.70): "
        f"{summary['high_priority']} | Mean probability: "
        f"{summary['mean_probability']}</p>"
        + out.to_html(index=False) + "</body></html>")
    text_report = (
        f"CHIPGUARD Batch Prediction Report\nModel: {model_name}\n"
        f"Customers scored: {summary['total']}\n"
        f"Predicted to accept: {summary['predicted_yes']}\n"
        f"High priority (>=0.70): {summary['high_priority']}\n"
        f"Mean probability: {summary['mean_probability']}\n\n"
        + out.to_string(index=False))
    _downloads[token] = {
        "csv": ("chipguard_predictions.csv",
                out.to_csv(index=False).encode(), "text/csv"),
        "html": ("chipguard_report.html", html_report.encode(), "text/html"),
        "txt": ("chipguard_report.txt", text_report.encode(), "text/plain"),
    }
    rows = []
    display = out.reset_index(drop=True)
    for i, row in display.head(100).iterrows():
        rows.append({
            "row": int(i) + 1, "Age": row.get("Age", ""), "Income": row.get("Income", ""),
            "CCAvg": row.get("CCAvg", ""), "Education": row.get("Education", ""),
            "probability": float(row["Loan_Acceptance_Probability"]),
            "prediction_label": "Yes" if row["Predicted_Personal_Loan"] == 1 else "No",
            "priority": row["Campaign_Priority"],
        })
    return render_template("results.html", rows=rows, summary=summary,
                           model_name=model_name, token=token)


@app.route("/download/<token>/<kind>")
def download(token, kind):
    item = _downloads.get(token, {}).get(kind)
    if item is None:
        abort(404)
    filename, data, mimetype = item
    return send_file(io.BytesIO(data), as_attachment=True,
                     download_name=filename, mimetype=mimetype)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
