from flask import Flask, render_template, request, send_file
import numpy as np
import joblib
import os
import csv
import sqlite3
from datetime import datetime

app = Flask(__name__)

# ----------------- Load Models -----------------
rf_model = joblib.load("random_forest_model.pkl")
log_reg_model = joblib.load("logistic_regression_model.pkl")
scaler = joblib.load("scaler (1).pkl")   # only needed for logistic regression


# ----------------- Routes -----------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    features = [
        "age", "sex", "cp", "trestbps", "chol",
        "thalach", "oldpeak", "exang"
    ]
    input_data = [float(request.form[f]) for f in features]
    final_input = np.array([input_data])

    # Decide model
    model_choice = request.form.get("model_choice", "rf")  # default: rf
    if model_choice == "log_reg":
        final_input = scaler.transform(final_input)
        model = log_reg_model
    else:
        model = rf_model

    # Predict probability
    prob = float(model.predict_proba(final_input)[0][1])  # probability of class 1
    prediction = "High Risk" if prob > 0.5 else "Low Risk"

    # Feature importance
    if hasattr(model, "feature_importances_"):  # Random Forest
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):  # Logistic Regression
        importances = abs(model.coef_[0])
    else:
        importances = [0] * len(features)

    feature_importance = list(zip(features, importances))

    # Save prediction to SQLite
    conn = sqlite3.connect("heart_history.db")
    c = conn.cursor()
    c.execute("""
    INSERT INTO predictions 
    (age, sex, cp, trestbps, chol, thalach, oldpeak, exang, prediction, probability, model_name, timestamp) 
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        input_data[0], input_data[1], input_data[2], input_data[3],
        input_data[4], input_data[5], input_data[6], input_data[7],
        prediction, prob, model_choice,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

    return render_template(
        "results.html",
        prediction=prediction,
        probability=round(prob, 3),
        feature_importance=feature_importance,
        model_used="Random Forest" if model_choice == "rf" else "Logistic Regression"
    )


@app.route("/history")
def history():
    conn = sqlite3.connect("heart_history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM predictions ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()

    # Prepare chart data
    timestamps = [row[12] for row in rows]   # timestamp
    probabilities = [row[10] for row in rows] # probability
    predictions = [row[9] for row in rows]   # prediction
    models = [row[11] for row in rows]       # model_name

    return render_template(
        "history.html",
        rows=rows,
        timestamps=timestamps,
        probabilities=probabilities,
        predictions=predictions,
        models=models
    )


@app.route("/download_history")
def download_history():
    conn = sqlite3.connect("heart_history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM predictions")
    rows = c.fetchall()
    conn.close()

    filename = "predictions_export.csv"
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ID", "Age", "Sex", "CP", "BP", "Chol",
            "Thalach", "Oldpeak", "Exang",
            "Prediction", "Probability", "Model", "Timestamp"
        ])
        writer.writerows(rows)

    return send_file(filename, as_attachment=True)


# ----------------- Run -----------------
if __name__ == "__main__":
    app.run(debug=True)
