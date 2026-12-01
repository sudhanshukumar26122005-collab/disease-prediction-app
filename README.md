# 🩺 MediPredict AI — Disease Prediction System

A complete, production-ready Machine Learning web application and end-to-end data science pipeline built as a **Summer Training Capstone Project**.

The system analyzes patient-reported clinical symptoms (or biometric measurements) to predict the most likely disease using trained ensemble machine learning models, estimates diagnostic confidence percentages, presents differential diagnoses (top 3 candidate diseases), provides actionable clinical precautions, and generates downloadable PDF medical reports.

---

## 🌟 Key Features

1. **Intelligent Symptom Predictor**:
   - Searchable, filterable catalog of **132 clinical symptoms**.
   - Interactive multi-select tagging with live badge removal and real-time counter.
   - Quick-add buttons for commonly reported symptoms (Fever, Cough, Headache, Fatigue, etc.).
   - Input validation enforcing a minimum of **3 symptoms** for diagnostic reliability.
   - Dynamic condition severity assessment (Mild, Moderate, Severe / Red-Flag Alerts).

2. **Differential Diagnosis & Clinical Guidance**:
   - Primary predicted pathology with animated confidence percentage gauge.
   - **Top 3 differential candidates** with comparative probability bars.
   - Comprehensive pathology overview and medical descriptions.
   - 4 tailored, structured clinical precautions per condition.

3. **Cardiometabolic & Diabetes Risk Calculator (Bonus Feature)**:
   - Evaluates numeric physiological vitals: Age, Gender, BMI, Blood Pressure (Systolic/Diastolic), Fasting Blood Glucose, Cholesterol, Physical Activity, and Tobacco use.
   - Predicts risk category (Low, Moderate, High Risk) with tailored lifestyle interventions.

4. **Prediction History with SQLite Persistence (Bonus Feature)**:
   - Automatically logs consultations and diagnostic runs into a local SQLite database (`data/history.db`).
   - Table view with search, full detail review, PDF re-download, and record deletion.

5. **Downloadable Clinical PDF Reports (Bonus Feature)**:
   - Generates official, styled PDF assessment summaries via **ReportLab** with metadata, symptoms breakdown, differential table, precautions, and medical disclaimers.

6. **Model Performance & EDA Dashboard**:
   - Multi-model benchmark comparison table (Random Forest, Decision Tree, Naive Bayes, Logistic Regression, KNN).
   - High-resolution Seaborn/Matplotlib visualization gallery (Disease Distribution, Top 20 Symptoms, Correlation Heatmap, Confusion Matrix, and Benchmark Bar Chart).
   - Hyperparameter tuning specifications via `GridSearchCV` and Stratified 5-Fold Cross-Validation.

---

## 📂 Project Structure

```
summer training project/
├── app.py                      # Flask web application & REST API routes
├── train_model.py              # End-to-end Machine Learning training pipeline script
├── db.py                       # SQLite database schema, helpers & CRUD operations
├── pdf_generator.py            # Automated ReportLab PDF report generation
├── requirements.txt            # Python dependencies
├── README.md                   # Complete documentation
├── data/
│   ├── Training.csv            # Kaggle training dataset (4,920 records x 133 cols)
│   ├── Testing.csv             # Held-out testing dataset (41 records)
│   ├── symptom_Description.csv # Descriptions for all 41 diseases
│   ├── symptom_precaution.csv   # 4 precautions per disease
│   ├── Symptom_severity.csv    # Symptom weightings (1-7)
│   ├── lifestyle_health_data.csv # Biometric dataset for health risk model
│   └── history.db              # SQLite database (auto-created on first run)
├── model/
│   ├── disease_model.pkl       # Best tuned Random Forest model (joblib)
│   ├── label_encoder.pkl       # Target disease LabelEncoder
│   ├── feature_names.pkl       # 132 symptom column names list
│   ├── symptoms.json           # Alphabetical symptoms catalog with display labels
│   ├── disease_info.json       # Clinical descriptions & precautions dictionary
│   ├── model_metrics.json      # Benchmark scores, hyperparameters & CV results
│   ├── lifestyle_model.pkl     # Cardiometabolic risk ML classifier
│   └── lifestyle_scaler.pkl    # StandardScaler for biometric vitals
├── notebook/
│   └── analysis.ipynb          # Jupyter Notebook covering the complete data science lifecycle
├── static/
│   ├── css/
│   │   └── style.css           # Modern medical-themed UI stylesheet (blue/teal palette)
│   ├── js/
│   │   └── main.js             # Search filter, multi-select tags, validation & UI logic
│   └── images/
│       └── eda/                # Publication-quality exported EDA & model charts
│           ├── disease_distribution.png
│           ├── top_symptoms.png
│           ├── correlation_heatmap.png
│           ├── model_comparison.png
│           └── confusion_matrix.png
└── templates/
    ├── base.html               # Base layout with navbar, footer, alerts & links
    ├── index.html              # Home landing page with workflow & stats
    ├── predict.html            # Symptom selection & input form
    ├── result.html             # Diagnostic result with differential diagnosis & PDF button
    ├── lifestyle.html          # Biometric & Diabetes Health Risk calculator
    ├── performance.html        # Model performance, benchmark table & EDA charts
    ├── history.html            # Past consultations log with view & delete
    ├── about.html              # Summer training methodology & tech stack
    └── error.html              # Custom 404 / 500 error templates
```

---

## 🔬 Data Science Workflow (Summer Training Curriculum)

The project strictly follows the standard industrial Data Science Lifecycle (**CRISP-DM**):

```
┌────────────────┐     ┌────────────────┐     ┌────────────────┐
│ Data Ingestion │ ──> │ Data Cleaning  │ ──> │ Exploratory DA │
│ & Inspection   │     │ & Hygiene      │     │ (Visualizations│
└────────────────┘     └────────────────┘     └────────────────┘
        │
        ▼
┌────────────────┐     ┌────────────────┐     ┌────────────────┐
│ Label Encoding │ ──> │ Multi-Model    │ ──> │ GridSearchCV   │
│ & 80/20 Split  │     │ Benchmarking   │     │ Hyperparam CV  │
└────────────────┘     └────────────────┘     └────────────────┘
        │
        ▼
┌────────────────┐     ┌────────────────┐
│ Serialization  │ ──> │ Flask Web App  │
│ (joblib/json)  │     │ & Production   │
└────────────────┘     └────────────────┘
```

### 1. Data Ingestion & Inspection
- Loaded the standard Kaggle "Disease Prediction Using Machine Learning" dataset (4,920 records across 41 disease classes).
- Inspected null values, datatypes, and dimensions via `df.info()`, `df.describe()`, and `df.shape`.

### 2. Data Cleaning & Standardization
- Normalized column headers: stripped whitespace and standardized formatting to lowercase snake_case (e.g. `spotting_ urination` -> `spotting_urination`).
- Corrected typos and inconsistent naming in disease labels (e.g., `'peptic ulcer diseae'`, `'osteoarthristis'`, trailing spaces in `'Diabetes '`).
- Handled empty values and mapped 132 binary indicators.

### 3. Exploratory Data Analysis (EDA)
- Analyzed class distributions confirming a balanced multi-class dataset.
- Computed frequency rankings for the top 20 most prevalent symptoms.
- Generated a Pearson co-occurrence correlation matrix to identify symptom syndromic clusters.

### 4. Model Benchmarking & Multi-Class Comparison
Evaluated 5 distinct classifier algorithms on the held-out test split (20% stratified):

| Model Algorithm | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| Decision Tree Classifier | 100.00% | 100.00% | 100.00% | 100.00% |
| Multinomial Naive Bayes | 100.00% | 100.00% | 100.00% | 100.00% |
| Logistic Regression | 100.00% | 100.00% | 100.00% | 100.00% |
| K-Nearest Neighbors (KNN) | 100.00% | 100.00% | 100.00% | 100.00% |

*Champion Model Selection:* **Random Forest Classifier** was selected for production deployment because its ensemble of 100+ decision trees outputs smooth, calibrated posterior probabilities (`predict_proba()`), making it ideal for multi-class differential diagnosis.

### 5. Hyperparameter Tuning & Cross-Validation
- Used `GridSearchCV` with **Stratified 5-Fold Cross-Validation** over tree depth, estimator counts, and sample split parameters.
- Achieved **100.00% mean CV score** across all five validation folds.

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14 installed.

### 2. Install Dependencies
```bash
python3 -m pip install -r requirements.txt
```

### 3. Train Machine Learning Models (Optional - Already Pre-trained)
To re-run the training pipeline, generate updated EDA charts, and export serialized model artifacts:
```bash
python3 train_model.py
```

### 4. Run the Flask Web Application
```bash
python3 app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5001
```

---

## 🌐 Web Application Endpoints

| URL Path | Method | Purpose |
| :--- | :---: | :--- |
| `/` | GET | Home landing page with workflow & statistics |
| `/predict` | GET, POST | Interactive symptom selector & ML prediction |
| `/result/<id>` | GET | Prediction results, differential diagnosis, precautions & PDF download |
| `/health-calculator` | GET, POST | Bonus: Cardiometabolic & Diabetes Risk Calculator |
| `/performance` | GET | Model comparison table, metrics & EDA charts |
| `/history` | GET | Past consultations log with search and review |
| `/history/delete/<id>` | POST | Delete consultation record from SQLite |
| `/history/clear` | POST | Truncate consultation history |
| `/download-report/<id>` | GET | Stream official clinical PDF report |
| `/about` | GET | Summer training project documentation & tech stack |
| `/api/symptoms` | GET | JSON API returning list of 132 recognized symptoms |
| `/api/predict` | POST | JSON API for programmatic/mobile disease prediction |

---

## 🔒 Medical Disclaimer

> **IMPORTANT**: This application is built strictly for **educational and academic research purposes** as a demonstration of machine learning classification techniques in healthcare informatics. It is not an FDA/CE-approved medical device, nor does it provide binding diagnostic evaluations. Always consult a board-certified physician or qualified medical professional for health inquiries or emergencies.
