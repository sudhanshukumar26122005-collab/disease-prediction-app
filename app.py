"""
app.py
======
Disease Prediction System - Flask Web Application
Summer Training Project in Machine Learning & Web Deployment

Tech Stack:
- Backend: Flask, Python 3
- Data & ML: pandas, numpy, scikit-learn, joblib
- Database: SQLite (consultation history)
- Reports: ReportLab (PDF generation)
- Frontend: HTML5, CSS3, Bootstrap 5, Bootstrap Icons
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask, render_template, request, redirect, url_for, flash, jsonify, send_file, abort
)

import db
import pdf_generator

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "medipredict-summer-training-key-2026")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ---------------------------------------------------------
# Load Machine Learning Artifacts & Metadata
# ---------------------------------------------------------
print("Loading Machine Learning artifacts and models...")

disease_model_path = os.path.join(MODEL_DIR, "disease_model.pkl")
label_encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
feature_names_path = os.path.join(MODEL_DIR, "feature_names.pkl")
symptoms_json_path = os.path.join(MODEL_DIR, "symptoms.json")
disease_info_path = os.path.join(MODEL_DIR, "disease_info.json")
model_metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")
lifestyle_model_path = os.path.join(MODEL_DIR, "lifestyle_model.pkl")
lifestyle_scaler_path = os.path.join(MODEL_DIR, "lifestyle_scaler.pkl")

# Verify core files
for path, desc in [
    (disease_model_path, "Disease Model"),
    (label_encoder_path, "Label Encoder"),
    (feature_names_path, "Feature Names"),
    (symptoms_json_path, "Symptoms Catalog"),
    (disease_info_path, "Disease Info"),
    (model_metrics_path, "Model Metrics")
]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required artifact: {desc} at {path}. Run train_model.py first.")

disease_model = joblib.load(disease_model_path)
label_encoder = joblib.load(label_encoder_path)
feature_names = joblib.load(feature_names_path)

with open(symptoms_json_path, "r", encoding="utf-8") as f:
    symptoms_catalog = json.load(f)

with open(disease_info_path, "r", encoding="utf-8") as f:
    disease_info = json.load(f)

with open(model_metrics_path, "r", encoding="utf-8") as f:
    model_metrics = json.load(f)

# Load optional lifestyle risk model
lifestyle_model = None
lifestyle_scaler = None
if os.path.exists(lifestyle_model_path) and os.path.exists(lifestyle_scaler_path):
    lifestyle_model = joblib.load(lifestyle_model_path)
    lifestyle_scaler = joblib.load(lifestyle_scaler_path)

# Symptom lookup mapping for fast inference
symptom_id_to_label = {item['id']: item['label'] for item in symptoms_catalog}
symptom_id_to_weight = {item['id']: item.get('weight', 3) for item in symptoms_catalog}

# Curated list of popular symptoms for quick-selection pills
POPULAR_SYMPTOMS = [
    {"id": "high_fever", "label": "High Fever"},
    {"id": "cough", "label": "Cough"},
    {"id": "headache", "label": "Headache"},
    {"id": "fatigue", "label": "Fatigue"},
    {"id": "vomiting", "label": "Vomiting"},
    {"id": "chills", "label": "Chills"},
    {"id": "joint_pain", "label": "Joint Pain"},
    {"id": "skin_rash", "label": "Skin Rash"},
    {"id": "itching", "label": "Itching"},
    {"id": "chest_pain", "label": "Chest Pain"},
    {"id": "breathlessness", "label": "Breathlessness"},
    {"id": "nausea", "label": "Nausea"},
    {"id": "loss_of_appetite", "label": "Loss Of Appetite"},
    {"id": "abdominal_pain", "label": "Abdominal Pain"},
    {"id": "dizziness", "label": "Dizziness"}
]

# Initialize SQLite database
db.init_db()
print("MediPredict AI Web Application initialized successfully.")

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def calculate_severity(selected_ids):
    """Calculates condition severity based on symptoms weights."""
    if not selected_ids:
        return "Mild"
    total_weight = sum(symptom_id_to_weight.get(s, 3) for s in selected_ids)
    avg_weight = total_weight / len(selected_ids)
    
    # Check for acute red-flag symptoms
    critical_symptoms = {
        'chest_pain', 'breathlessness', 'coma', 'stomach_bleeding', 
        'altered_sensorium', 'acute_liver_failure', 'loss_of_balance'
    }
    has_critical = any(s in critical_symptoms for s in selected_ids)
    
    if has_critical or avg_weight >= 5.0 or total_weight >= 22:
        return "Severe (Seek Urgent Care)"
    elif avg_weight >= 3.6 or total_weight >= 14:
        return "Moderate"
    else:
        return "Mild"

# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------

@app.route("/")
def index():
    """Home page with project introduction, features, and key statistics."""
    stats = {
        "symptoms_count": len(symptoms_catalog),
        "diseases_count": len(label_encoder.classes_),
        "accuracy": model_metrics.get("best_model", {}).get("test_accuracy", 100.0),
        "models_count": len(model_metrics.get("benchmark", [])) or 5
    }
    return render_template("index.html", stats=stats, popular_symptoms=POPULAR_SYMPTOMS[:8])


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    Symptom Prediction Page.
    GET: Displays searchable multi-select symptom form.
    POST: Validates input (>= 3 symptoms), computes prediction, saves to DB, and redirects.
    """
    if request.method == "POST":
        selected_symptoms = request.form.getlist("symptoms")
        patient_name = request.form.get("patient_name", "").strip() or "Guest Patient"
        patient_age = request.form.get("patient_age", "").strip()
        patient_gender = request.form.get("patient_gender", "").strip()
        notes = request.form.get("notes", "").strip()

        # Input Validation: Require at least 3 symptoms
        if not selected_symptoms or len(selected_symptoms) < 3:
            flash("Please select at least 3 symptoms for an accurate differential diagnosis.", "warning")
            return render_template(
                "predict.html",
                symptoms=symptoms_catalog,
                popular_symptoms=POPULAR_SYMPTOMS,
                selected=selected_symptoms,
                patient_name=patient_name,
                patient_age=patient_age,
                patient_gender=patient_gender
            )

        # Build feature vector
        input_vector = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
        valid_selected = []
        for s in selected_symptoms:
            s_clean = s.strip().lower()
            if s_clean in input_vector.columns:
                input_vector.loc[0, s_clean] = 1
                valid_selected.append(s_clean)

        if len(valid_selected) < 3:
            flash("Selected symptoms were invalid. Please choose from the recognized symptoms list.", "danger")
            return redirect(url_for("predict"))

        # ML Inference: Random Forest Probability Distribution
        probs = disease_model.predict_proba(input_vector)[0]
        top_indices = np.argsort(probs)[::-1][:3]

        differential = []
        for idx in top_indices:
            disease_name = label_encoder.classes_[idx]
            conf = float(probs[idx]) * 100
            differential.append({
                "disease": disease_name,
                "confidence": round(conf, 2)
            })

        # Primary prediction
        primary_disease = differential[0]["disease"]
        primary_confidence = differential[0]["confidence"]

        # Calculate clinical severity
        severity = calculate_severity(valid_selected)

        # Fetch metadata
        meta = disease_info.get(primary_disease, {})
        description = meta.get(
            "description",
            f"{primary_disease} is a medical condition identified by machine learning analysis of patient symptom clusters."
        )
        precautions = meta.get(
            "precautions",
            ["Consult a licensed physician", "Rest adequately", "Stay well hydrated", "Monitor symptoms closely"]
        )

        # Form readable symptom names for display and reporting
        readable_symptoms = [symptom_id_to_label.get(s, s.replace('_', ' ').title()) for s in valid_selected]
        symptoms_str = ", ".join(readable_symptoms)

        # Save to SQLite History
        rec_id = db.save_prediction(
            prediction_type="symptom",
            input_summary=symptoms_str,
            primary_condition=primary_disease,
            confidence=primary_confidence,
            severity_level=severity,
            differential=differential,
            precautions=precautions,
            description=description,
            patient_name=patient_name,
            patient_age=int(patient_age) if patient_age.isdigit() else None,
            patient_gender=patient_gender if patient_gender else None,
            notes=notes
        )

        return redirect(url_for("view_result", record_id=rec_id))

    # GET request
    return render_template(
        "predict.html",
        symptoms=symptoms_catalog,
        popular_symptoms=POPULAR_SYMPTOMS,
        selected=[]
    )


@app.route("/result/<int:record_id>")
def view_result(record_id):
    """Result page displaying prediction, confidence, top 3 diseases, description, precautions, and PDF download."""
    record = db.get_prediction_by_id(record_id)
    if not record:
        flash("Assessment record not found.", "danger")
        return redirect(url_for("predict"))

    return render_template("result.html", result=record)


@app.route("/health-calculator", methods=["GET", "POST"])
def health_calculator():
    """
    Bonus Module: Cardiometabolic & Diabetes Health Risk Prediction.
    Accepts numerical health metrics (Age, BMI, Blood Pressure, Glucose, etc.)
    and computes predictive risk level.
    """
    if request.method == "POST":
        try:
            age = float(request.form.get("age", 45))
            gender = int(request.form.get("gender", 1)) # 0: Female, 1: Male
            bmi = float(request.form.get("bmi", 26.5))
            systolic = float(request.form.get("systolic_bp", 125))
            diastolic = float(request.form.get("diastolic_bp", 82))
            glucose = float(request.form.get("glucose", 110))
            cholesterol = float(request.form.get("cholesterol", 200))
            activity = int(request.form.get("physical_activity", 1))
            smoking = int(request.form.get("smoking", 0))
            patient_name = request.form.get("patient_name", "").strip() or "Guest Patient"

            input_features = pd.DataFrame([{
                'age': age,
                'gender': gender,
                'bmi': bmi,
                'systolic_bp': systolic,
                'diastolic_bp': diastolic,
                'glucose': glucose,
                'cholesterol': cholesterol,
                'physical_activity': activity,
                'smoking': smoking
            }])

            if lifestyle_model and lifestyle_scaler:
                scaled_input = lifestyle_scaler.transform(input_features)
                probs = lifestyle_model.predict_proba(scaled_input)[0]
                pred_class = int(np.argmax(probs))
                confidence = float(probs[pred_class]) * 100
            else:
                # Fallback rule-based risk calculation
                risk_points = (age / 15) + (bmi > 25)*2 + (systolic > 135)*2 + (glucose > 105)*3
                pred_class = 2 if risk_points > 8 else (1 if risk_points > 4 else 0)
                confidence = 85.0

            risk_levels = [
                ("Low Cardiometabolic Risk", "Low Risk", "success", [
                    "Maintain balanced diet rich in leafy greens and fiber",
                    "Engage in at least 150 minutes of moderate cardio weekly",
                    "Continue routine annual health checkups",
                    "Keep hydration and sleep schedule optimal"
                ]),
                ("Moderate Cardiometabolic Risk", "Moderate Risk", "warning", [
                    "Schedule a blood work and glycemic panel checkup",
                    "Reduce dietary sodium and refined carbohydrates",
                    "Target 30 minutes of daily physical exercise",
                    "Monitor resting blood pressure bi-weekly"
                ]),
                ("High Cardiometabolic & Diabetes Risk", "High Risk", "danger", [
                    "Consult a physician or cardiologist promptly",
                    "Perform comprehensive HbA1c and lipid profiling",
                    "Adopt medically supervised dietary intervention",
                    "Establish a regular vital signs monitoring log"
                ])
            ]

            condition_label, severity_badge, alert_type, lifestyle_precautions = risk_levels[pred_class]
            
            input_summary = (
                f"Age: {int(age)} | BMI: {bmi:.1f} | BP: {int(systolic)}/{int(diastolic)} mmHg | "
                f"Fasting Glucose: {int(glucose)} mg/dL | Cholesterol: {int(cholesterol)} mg/dL"
            )

            rec_id = db.save_prediction(
                prediction_type="lifestyle",
                input_summary=input_summary,
                primary_condition=condition_label,
                confidence=round(confidence, 2),
                severity_level=severity_badge,
                differential=[
                    {"disease": "Low Cardiometabolic Risk", "confidence": round(probs[0]*100, 2) if lifestyle_model else 15.0},
                    {"disease": "Moderate Cardiometabolic Risk", "confidence": round(probs[1]*100, 2) if lifestyle_model else 35.0},
                    {"disease": "High Cardiometabolic Risk", "confidence": round(probs[2]*100, 2) if lifestyle_model else 50.0}
                ],
                precautions=lifestyle_precautions,
                description="Cardiometabolic risk assessment evaluates probability of developing cardiovascular disorders, hypertension, and Type-2 Diabetes based on biometric and lifestyle indicators.",
                patient_name=patient_name,
                patient_age=int(age),
                patient_gender="Male" if gender == 1 else "Female"
            )

            return redirect(url_for("view_result", record_id=rec_id))

        except Exception as e:
            flash(f"Error evaluating biometric inputs: {str(e)}", "danger")
            return redirect(url_for("health_calculator"))

    return render_template("lifestyle.html")


@app.route("/performance")
def performance():
    """Model Performance page showing accuracy, benchmark comparisons, and EDA charts."""
    return render_template(
        "performance.html",
        metrics=model_metrics,
        benchmark=model_metrics.get("benchmark", [])
    )


@app.route("/history")
def history():
    """Consultation and prediction history stored in SQLite."""
    records = db.get_all_predictions()
    return render_template("history.html", records=records)


@app.route("/history/delete/<int:record_id>", methods=["POST"])
def delete_record(record_id):
    """Deletes a history record."""
    db.delete_prediction(record_id)
    flash(f"Record #{record_id} deleted successfully.", "info")
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
def clear_history():
    """Clears all consultation history."""
    db.clear_all_predictions()
    flash("Prediction history cleared.", "info")
    return redirect(url_for("history"))


@app.route("/download-report/<int:record_id>")
def download_report(record_id):
    """Generates and serves downloadable clinical PDF report."""
    record = db.get_prediction_by_id(record_id)
    if not record:
        abort(404)

    pdf_buffer = pdf_generator.generate_pdf_report(record)
    safe_name = (record.get("primary_condition") or "report").replace(" ", "_").replace("/", "_")
    filename = f"MediPredict_Report_{record_id}_{safe_name}.pdf"

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/pdf"
    )


@app.route("/about")
def about():
    """About page describing project, summer training workflow, and technologies."""
    return render_template("about.html")


# ---------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------
@app.route("/api/symptoms")
def api_symptoms():
    """Returns list of symptoms for auto-complete or third-party integrations."""
    return jsonify({
        "status": "success",
        "count": len(symptoms_catalog),
        "symptoms": symptoms_catalog
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON REST API endpoint for disease prediction."""
    data = request.get_json(silent=True) or {}
    symptoms = data.get("symptoms", [])

    if not symptoms or len(symptoms) < 3:
        return jsonify({
            "status": "error",
            "message": "At least 3 valid symptoms are required."
        }), 400

    input_vector = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
    matched = []
    for s in symptoms:
        s_clean = s.strip().lower()
        if s_clean in input_vector.columns:
            input_vector.loc[0, s_clean] = 1
            matched.append(s_clean)

    if len(matched) < 3:
        return jsonify({
            "status": "error",
            "message": "Fewer than 3 provided symptoms matched known clinical features."
        }), 400

    probs = disease_model.predict_proba(input_vector)[0]
    top_indices = np.argsort(probs)[::-1][:3]

    differential = []
    for idx in top_indices:
        differential.append({
            "disease": label_encoder.classes_[idx],
            "confidence": round(float(probs[idx]) * 100, 2)
        })

    primary = differential[0]["disease"]
    meta = disease_info.get(primary, {})

    return jsonify({
        "status": "success",
        "primary_prediction": primary,
        "confidence": differential[0]["confidence"],
        "severity": calculate_severity(matched),
        "differential_diagnoses": differential,
        "description": meta.get("description", ""),
        "precautions": meta.get("precautions", []),
        "matched_symptoms": matched
    })


# ---------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------
@app.errorhandler(404)
def page_not_found(e):
    return render_template("error.html", code=404, message="The requested healthcare resource was not found."), 404

@app.errorhandler(500)
def internal_server_error(e):
    return render_template("error.html", code=500, message="An internal server error occurred in the prediction pipeline."), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"\nStarting MediPredict AI Flask Application on http://127.0.0.1:{port} ...")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
