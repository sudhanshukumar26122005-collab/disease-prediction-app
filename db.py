"""
db.py
=====
SQLite database management for Disease Prediction System.
Handles schema initialization, saving patient predictions,
querying history, and deleting records.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history.db")

def get_connection():
    """Returns a SQLite connection with row factory configured."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if not already present."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            patient_name TEXT,
            patient_age INTEGER,
            patient_gender TEXT,
            prediction_type TEXT NOT NULL,
            input_summary TEXT NOT NULL,
            primary_condition TEXT NOT NULL,
            confidence REAL NOT NULL,
            severity_level TEXT,
            differential_json TEXT,
            precautions_json TEXT,
            description TEXT,
            notes TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_prediction(
    prediction_type,
    input_summary,
    primary_condition,
    confidence,
    severity_level="Moderate",
    differential=None,
    precautions=None,
    description="",
    patient_name="Guest Patient",
    patient_age=None,
    patient_gender=None,
    notes=""
):
    """Saves a new prediction consultation record into SQLite and returns the inserted ID."""
    conn = get_connection()
    cursor = conn.cursor()
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    diff_json = json.dumps(differential or [])
    prec_json = json.dumps(precautions or [])
    
    cursor.execute("""
        INSERT INTO predictions (
            timestamp, patient_name, patient_age, patient_gender,
            prediction_type, input_summary, primary_condition,
            confidence, severity_level, differential_json,
            precautions_json, description, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp, patient_name, patient_age, patient_gender,
        prediction_type, input_summary, primary_condition,
        confidence, severity_level, diff_json,
        prec_json, description, notes
    ))
    
    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id

def get_prediction_by_id(record_id):
    """Retrieves a single prediction by ID with JSON fields deserialized."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions WHERE id = ?", (record_id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
        
    data = dict(row)
    try:
        data["differential"] = json.loads(data.get("differential_json") or "[]")
    except Exception:
        data["differential"] = []
        
    try:
        data["precautions"] = json.loads(data.get("precautions_json") or "[]")
    except Exception:
        data["precautions"] = []
        
    return data

def get_all_predictions(limit=100):
    """Retrieves prediction history in descending order of creation."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for r in rows:
        item = dict(r)
        try:
            item["differential"] = json.loads(item.get("differential_json") or "[]")
        except Exception:
            item["differential"] = []
        try:
            item["precautions"] = json.loads(item.get("precautions_json") or "[]")
        except Exception:
            item["precautions"] = []
        results.append(item)
    return results

def delete_prediction(record_id):
    """Deletes a single prediction from SQLite."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()

def clear_all_predictions():
    """Truncates the prediction history."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()
