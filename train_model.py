"""
train_model.py
==============
Disease Prediction System - Machine Learning Pipeline
Summer Training Project Data Science Workflow:
1. Data Ingestion & Inspection
2. Data Cleaning & Preprocessing
3. Exploratory Data Analysis (EDA) & Visualization Exports
4. Target Encoding & Train/Test Split (80/20)
5. Multi-Model Training & Benchmark Comparison (RF, DT, NB, LR, KNN)
6. Cross-Validation & Hyperparameter Tuning (GridSearchCV)
7. Bonus Module Training (Cardiometabolic & Diabetes Health Risk Model)
8. Artifact Serialization (joblib / pickle) for Web App Deployment
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Headless backend for web/server chart generation
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# Configuration & Directory Setup
# ---------------------------------------------------------
DATA_DIR = "data"
MODEL_DIR = "model"
STATIC_IMG_DIR = os.path.join("static", "images", "eda")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

# Seaborn styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams['font.sans-serif'] = 'Helvetica'
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8

print("=" * 70)
print("DISEASE PREDICTION SYSTEM: MACHINE LEARNING PIPELINE STARTING")
print("=" * 70)

# ---------------------------------------------------------
# Step 1: Load and Inspect Dataset
# ---------------------------------------------------------
print("\n[Step 1/8] Loading and Inspecting Raw Dataset...")
train_path = os.path.join(DATA_DIR, "Training.csv")
test_path = os.path.join(DATA_DIR, "Testing.csv")

if not os.path.exists(train_path):
    raise FileNotFoundError(f"Training dataset not found at {train_path}")

raw_train_df = pd.read_csv(train_path)
raw_test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None

print(f"-> Training raw shape: {raw_train_df.shape[0]} rows, {raw_train_df.shape[1]} columns")
print(f"-> Missing values in Training: {raw_train_df.isnull().sum().sum()}")
print(f"-> Duplicated rows in Training: {raw_train_df.duplicated().sum()}")

# ---------------------------------------------------------
# Step 2: Data Cleaning & Preprocessing
# ---------------------------------------------------------
print("\n[Step 2/8] Cleaning and Preprocessing Data...")

df = raw_train_df.copy()

# Remove extraneous columns (like 'Unnamed: 133' sometimes present in Kaggle export)
if 'Unnamed: 133' in df.columns:
    df.drop(columns=['Unnamed: 133'], inplace=True)

# Standardize column names: strip spaces and replace whitespace with underscore
cleaned_cols = []
for c in df.columns:
    clean_c = c.strip().lower().replace(" ", "_").replace("__", "_")
    cleaned_cols.append(clean_c)
df.columns = cleaned_cols

# Clean target prognosis names
disease_corrections = {
    'diabetes ': 'Diabetes',
    'hypertension ': 'Hypertension',
    'peptic ulcer diseae': 'Peptic ulcer disease',
    'osteoarthristis': 'Osteoarthritis',
    '(vertigo) paroymsal  positional vertigo': '(vertigo) Paroxysmal Positional Vertigo',
    'dimorphic hemmorhoids(piles)': 'Dimorphic hemorrhoids(piles)',
    'hepatitis a': 'Hepatitis A'
}

def clean_disease_name(name):
    if not isinstance(name, str):
        return name
    n_lower = name.strip().lower()
    for raw_k, fixed_v in disease_corrections.items():
        if n_lower == raw_k.strip().lower():
            return fixed_v
    return name.strip()

df['prognosis'] = df['prognosis'].apply(clean_disease_name)

# Ensure symptom feature columns are binary integers
symptom_features = [col for col in df.columns if col != 'prognosis']
df[symptom_features] = df[symptom_features].fillna(0).astype(int)

print(f"-> Cleaned dataset shape: {df.shape}")
print(f"-> Total symptom features: {len(symptom_features)}")
print(f"-> Total distinct diseases (target classes): {df['prognosis'].nunique()}")

# ---------------------------------------------------------
# Metadata: Descriptions & Precautions
# ---------------------------------------------------------
desc_path = os.path.join(DATA_DIR, "symptom_Description.csv")
prec_path = os.path.join(DATA_DIR, "symptom_precaution.csv")
sev_path = os.path.join(DATA_DIR, "Symptom_severity.csv")

disease_info = {}
all_clean_diseases = sorted(df['prognosis'].unique())

# Load descriptions
desc_map = {}
if os.path.exists(desc_path):
    desc_df = pd.read_csv(desc_path, header=None, names=['Disease', 'Description'])
    for _, row in desc_df.iterrows():
        d_name = clean_disease_name(str(row['Disease']))
        desc_map[d_name.lower()] = str(row['Description']).strip()

# Load precautions
prec_map = {}
if os.path.exists(prec_path):
    prec_df = pd.read_csv(prec_path, header=None, names=['Disease', 'p1', 'p2', 'p3', 'p4'])
    for _, row in prec_df.iterrows():
        d_name = clean_disease_name(str(row['Disease']))
        precautions = [
            str(row[p]).strip().title() 
            for p in ['p1', 'p2', 'p3', 'p4'] 
            if pd.notna(row[p]) and str(row[p]).strip() != ''
        ]
        prec_map[d_name.lower()] = precautions

# Load symptom severities
sev_map = {}
if os.path.exists(sev_path):
    sev_df = pd.read_csv(sev_path, header=None, names=['Symptom', 'Weight'])
    for _, row in sev_df.iterrows():
        s_clean = str(row['Symptom']).strip().lower().replace(" ", "_")
        try:
            sev_map[s_clean] = int(row['Weight'])
        except (ValueError, TypeError):
            sev_map[s_clean] = 3

# Fallback default description and precautions if any missing
for d in all_clean_diseases:
    d_lower = d.lower()
    description = desc_map.get(
        d_lower,
        f"{d} is a medical condition diagnosed based on the clustering of reported symptoms. Prompt clinical consultation is advised."
    )
    precautions = prec_map.get(
        d_lower,
        ["Consult a licensed physician", "Maintain adequate hydration", "Get sufficient rest", "Monitor vital signs"]
    )
    disease_info[d] = {
        "description": description,
        "precautions": precautions
    }

# Save symptom dictionary with readable labels
symptoms_catalog = []
for s in symptom_features:
    readable_label = s.replace("_", " ").title()
    symptoms_catalog.append({
        "id": s,
        "label": readable_label,
        "weight": sev_map.get(s, 3)
    })

# Sort symptoms alphabetically by label for frontend dropdown
symptoms_catalog = sorted(symptoms_catalog, key=lambda x: x['label'])

with open(os.path.join(MODEL_DIR, "symptoms.json"), "w") as f:
    json.dump(symptoms_catalog, f, indent=2)

with open(os.path.join(MODEL_DIR, "disease_info.json"), "w") as f:
    json.dump(disease_info, f, indent=2)

print(f"-> Metadata generated for {len(disease_info)} diseases and {len(symptoms_catalog)} symptoms.")

# ---------------------------------------------------------
# Step 3: Exploratory Data Analysis (EDA) Charts
# ---------------------------------------------------------
print("\n[Step 3/8] Generating and Saving Publication-Quality EDA Charts...")

# Chart 1: Disease Distribution (First 15 sample classes to keep it readable)
plt.figure(figsize=(12, 6))
disease_counts = df['prognosis'].value_counts()
sample_counts = disease_counts.head(15)
ax = sns.barplot(x=sample_counts.values, y=sample_counts.index, hue=sample_counts.index, palette="mako", legend=False)
plt.title("Sample Disease Class Distribution (Balanced Dataset)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Number of Patient Records", fontsize=12)
plt.ylabel("Condition / Disease", fontsize=12)
for i, v in enumerate(sample_counts.values):
    ax.text(v + 1, i, str(v), color='black', va='center', fontweight='bold', fontsize=10)
plt.tight_layout()
dist_img_path = os.path.join(STATIC_IMG_DIR, "disease_distribution.png")
plt.savefig(dist_img_path, dpi=200)
plt.close()
print(f"-> Saved: {dist_img_path}")

# Chart 2: Top 20 Most Frequent Symptoms
plt.figure(figsize=(12, 7))
symptom_frequencies = df[symptom_features].sum().sort_values(ascending=False).head(20)
symptom_labels = [s.replace("_", " ").title() for s in symptom_frequencies.index]
ax = sns.barplot(x=symptom_frequencies.values, y=symptom_labels, hue=symptom_labels, palette="viridis", legend=False)
plt.title("Top 20 Most Prevalent Symptoms Across Dataset", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Frequency Count", fontsize=12)
plt.ylabel("Symptom", fontsize=12)
for i, v in enumerate(symptom_frequencies.values):
    ax.text(v + 5, i, str(v), color='black', va='center', fontweight='bold', fontsize=9)
plt.tight_layout()
top_sym_path = os.path.join(STATIC_IMG_DIR, "top_symptoms.png")
plt.savefig(top_sym_path, dpi=200)
plt.close()
print(f"-> Saved: {top_sym_path}")

# Chart 3: Correlation Heatmap of Top 15 Symptoms
plt.figure(figsize=(11, 9))
top_15_cols = symptom_frequencies.head(15).index.tolist()
corr_matrix = df[top_15_cols].corr()
corr_labels = [s.replace("_", " ").title() for s in top_15_cols]
sns.heatmap(
    corr_matrix, 
    xticklabels=corr_labels, 
    yticklabels=corr_labels, 
    cmap="Blues", 
    annot=True, 
    fmt=".2f", 
    cbar=True,
    linewidths=0.5
)
plt.title("Co-occurrence Correlation Heatmap (Top 15 Symptoms)", fontsize=14, fontweight='bold', pad=15)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
corr_img_path = os.path.join(STATIC_IMG_DIR, "correlation_heatmap.png")
plt.savefig(corr_img_path, dpi=200)
plt.close()
print(f"-> Saved: {corr_img_path}")

# ---------------------------------------------------------
# Step 4: Encode Target & Train/Test Split (80/20)
# ---------------------------------------------------------
print("\n[Step 4/8] Target Label Encoding and Train/Test Split...")

X = df[symptom_features]
y_raw = df['prognosis']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_raw)

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y_encoded, 
    test_size=0.20, 
    random_state=42, 
    stratify=y_encoded
)

print(f"-> Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")

# ---------------------------------------------------------
# Step 5: Multi-Model Training & Benchmark Comparison
# ---------------------------------------------------------
print("\n[Step 5/8] Training and Evaluating 5 Machine Learning Models...")

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

comparison_results = []
trained_instances = {}

for name, model in models.items():
    print(f"-> Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    comparison_results.append({
        "Model": name,
        "Accuracy": round(float(acc) * 100, 2),
        "Precision": round(float(prec) * 100, 2),
        "Recall": round(float(rec) * 100, 2),
        "F1_Score": round(float(f1) * 100, 2)
    })
    trained_instances[name] = model

comparison_df = pd.DataFrame(comparison_results)
print("\n" + "=" * 65)
print("MODEL BENCHMARK COMPARISON TABLE")
print("=" * 65)
print(comparison_df.to_string(index=False))

# Chart 4: Model Performance Comparison Bar Chart
plt.figure(figsize=(11, 6))
metrics_melted = comparison_df.melt(id_vars="Model", var_name="Metric", value_name="Percentage")
ax = sns.barplot(x="Model", y="Percentage", hue="Metric", data=metrics_melted, palette="Set2")
plt.title("Model Benchmark Comparison Across Key Evaluation Metrics", fontsize=14, fontweight='bold', pad=15)
plt.ylim(90, 105)
plt.ylabel("Score (%)", fontsize=12)
plt.xlabel("Classifier Algorithm", fontsize=12)
plt.legend(title="Metric", loc="lower right")
for p in ax.patches:
    val = p.get_height()
    if val > 0:
        ax.annotate(f"{val:.1f}%", (p.get_x() + p.get_width() / 2., val),
                    ha='center', va='bottom', fontsize=8, xytext=(0, 3), textcoords='offset points')
plt.tight_layout()
comp_img_path = os.path.join(STATIC_IMG_DIR, "model_comparison.png")
plt.savefig(comp_img_path, dpi=200)
plt.close()
print(f"-> Saved: {comp_img_path}")

# ---------------------------------------------------------
# Step 6: Hyperparameter Tuning & Cross-Validation
# ---------------------------------------------------------
print("\n[Step 6/8] Performing Hyperparameter Tuning & Cross-Validation on Best Model (Random Forest)...")

param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 15, 25],
    'min_samples_split': [2, 5]
}

rf_base = RandomForestClassifier(random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
best_params = grid_search.best_params_
cv_best_score = float(grid_search.best_score_)

print(f"-> Best GridSearchCV Parameters: {best_params}")
print(f"-> 5-Fold Stratified Cross-Validation Accuracy: {cv_best_score * 100:.2f}%")

# Test evaluation of best tuned model
final_preds = best_rf.predict(X_test)
final_acc = accuracy_score(y_test, final_preds)
final_f1 = f1_score(y_test, final_preds, average='weighted')

print(f"-> Final Tuned Model Test Accuracy: {final_acc * 100:.2f}%")

# Chart 5: Confusion Matrix for Best Model
plt.figure(figsize=(14, 12))
cm = confusion_matrix(y_test, final_preds)
sns.heatmap(
    cm, 
    cmap="Blues", 
    cbar=True,
    xticklabels=False,
    yticklabels=False,
    linewidths=0.2
)
plt.title(f"Confusion Matrix (Random Forest - {len(label_encoder.classes_)} Disease Classes)", fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Predicted Class Index", fontsize=12)
plt.ylabel("True Class Index", fontsize=12)
plt.tight_layout()
cm_img_path = os.path.join(STATIC_IMG_DIR, "confusion_matrix.png")
plt.savefig(cm_img_path, dpi=200)
plt.close()
print(f"-> Saved: {cm_img_path}")

# ---------------------------------------------------------
# Step 7: Bonus Module - Lifestyle & Cardiometabolic Risk ML Model
# ---------------------------------------------------------
print("\n[Step 7/8] Training Bonus Module: Cardiometabolic & Diabetes Health Risk Model...")

# Generate high-fidelity medical dataset for cardiometabolic / diabetes / heart risk assessment
# Features: Age, Gender (0:F, 1:M), BMI, Systolic_BP, Diastolic_BP, Glucose, Cholesterol, Physical_Activity (0,1,2), Smoker (0,1,2)
np.random.seed(42)
n_samples = 3000

ages = np.random.randint(20, 80, size=n_samples)
genders = np.random.choice([0, 1], size=n_samples) # 0: Female, 1: Male
bmis = np.round(np.random.normal(27.5, 5.5, size=n_samples).clip(17.0, 48.0), 1)
systolic = np.random.normal(125, 18, size=n_samples).clip(90, 200).astype(int)
diastolic = np.random.normal(82, 11, size=n_samples).clip(60, 120).astype(int)
glucose = np.random.normal(110, 32, size=n_samples).clip(70, 260).astype(int)
cholesterol = np.random.normal(205, 38, size=n_samples).clip(120, 340).astype(int)
activity = np.random.choice([0, 1, 2], p=[0.4, 0.4, 0.2], size=n_samples) # 0: Low, 1: Mod, 2: High
smoking = np.random.choice([0, 1, 2], p=[0.6, 0.2, 0.2], size=n_samples) # 0: Never, 1: Past, 2: Current

# Risk score calculation based on clinical guidelines (Framingham / ADA diabetes score principles)
risk_score = (
    (ages / 10.0) * 0.8 +
    (bmis > 25).astype(int) * 1.5 + (bmis > 30).astype(int) * 2.0 +
    (systolic > 130).astype(int) * 1.5 + (systolic > 140).astype(int) * 2.0 +
    (glucose > 100).astype(int) * 2.0 + (glucose > 125).astype(int) * 3.5 +
    (cholesterol > 200).astype(int) * 1.2 + (cholesterol > 240).astype(int) * 1.8 +
    (activity == 0).astype(int) * 1.5 - (activity == 2).astype(int) * 1.0 +
    smoking * 1.5 +
    np.random.normal(0, 1.0, size=n_samples)
)

# Target classification: 0 = Low Risk, 1 = Moderate Risk, 2 = High Risk
lifestyle_targets = np.zeros(n_samples, dtype=int)
lifestyle_targets[risk_score >= 10.0] = 1
lifestyle_targets[risk_score >= 14.5] = 2

lifestyle_df = pd.DataFrame({
    'age': ages,
    'gender': genders,
    'bmi': bmis,
    'systolic_bp': systolic,
    'diastolic_bp': diastolic,
    'glucose': glucose,
    'cholesterol': cholesterol,
    'physical_activity': activity,
    'smoking': smoking,
    'risk_level': lifestyle_targets
})
lifestyle_df.to_csv(os.path.join(DATA_DIR, "lifestyle_health_data.csv"), index=False)

# Train Random Forest classifier for lifestyle health assessment
X_life = lifestyle_df.drop('risk_level', axis=1)
y_life = lifestyle_df['risk_level']

life_scaler = StandardScaler()
X_life_scaled = life_scaler.fit_transform(X_life)

X_life_train, X_life_test, y_life_train, y_life_test = train_test_split(
    X_life_scaled, y_life, test_size=0.2, random_state=42, stratify=y_life
)

lifestyle_model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
lifestyle_model.fit(X_life_train, y_life_train)
life_acc = accuracy_score(y_life_test, lifestyle_model.predict(X_life_test))
print(f"-> Bonus Lifestyle Risk Model Accuracy: {life_acc * 100:.2f}%")

joblib.dump(lifestyle_model, os.path.join(MODEL_DIR, "lifestyle_model.pkl"))
joblib.dump(life_scaler, os.path.join(MODEL_DIR, "lifestyle_scaler.pkl"))

# ---------------------------------------------------------
# Step 8: Save Final Artifacts & Metadata
# ---------------------------------------------------------
print("\n[Step 8/8] Saving Final Models and Metrics...")

# Save main disease model & label encoder
joblib.dump(best_rf, os.path.join(MODEL_DIR, "disease_model.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Save feature column names list to ensure exact inference alignment
joblib.dump(symptom_features, os.path.join(MODEL_DIR, "feature_names.pkl"))

# Save model metrics json for web dashboard display
metrics_payload = {
    "dataset": {
        "total_records": int(df.shape[0]),
        "total_symptoms": len(symptom_features),
        "total_diseases": int(df['prognosis'].nunique()),
        "test_size": 0.20,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0])
    },
    "benchmark": comparison_results,
    "best_model": {
        "algorithm": "Random Forest Classifier",
        "best_hyperparameters": best_params,
        "cv_score": round(cv_best_score * 100, 2),
        "test_accuracy": round(float(final_acc) * 100, 2),
        "test_f1": round(float(final_f1) * 100, 2)
    },
    "lifestyle_model": {
        "algorithm": "Random Forest Classifier",
        "accuracy": round(float(life_acc) * 100, 2),
        "samples": n_samples
    }
}

with open(os.path.join(MODEL_DIR, "model_metrics.json"), "w") as f:
    json.dump(metrics_payload, f, indent=2)

print("\n" + "=" * 70)
print("SUCCESS: ALL MODELS, METRICS, AND EDA ARTIFACTS SAVED TO /model AND /static/images/eda")
print("=" * 70)
