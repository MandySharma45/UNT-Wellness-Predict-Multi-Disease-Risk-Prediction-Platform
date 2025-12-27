
# app.py
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import os
import numpy as np
import pandas as pd

app = Flask(__name__)
app.secret_key = "mysecretkey"  # Needed for session

# -------------------------------
# Static User Accounts 
# -------------------------------
users = {
 
    # Doctors (with specialty)
    "dr_smith":    {"password": "heart123",  "role": "doctor", "specialty": "heart"},
    "dr_johnson":  {"password": "dia123",    "role": "doctor", "specialty": "diabetes"},
    "dr_williams": {"password": "cancer123", "role": "doctor", "specialty": "cancer"},

    # Nurse
    "nurse_amy": {"password": "nursepass", "role": "nurse"},

    # Lab Technician
    "labtech_john": {"password": "labpass", "role": "labtech"}
}

# ================================================================
# CREATE CSV FILES IF NOT EXIST
# ================================================================
if not os.path.exists("predictions.csv"):
    pd.DataFrame(columns=["patient_id", "username","disease", "prediction", "features", "timestamp"]).to_csv("predictions.csv", index=False)

if not os.path.exists("vitals.csv"):
    pd.DataFrame(columns=["patient_id", "blood_pressure", "heart_rate", "bmi", "timestamp"]).to_csv("vitals.csv", index=False)

if not os.path.exists("labs.csv"):
    pd.DataFrame(columns=["patient_id", "glucose", "hba1c", "cholesterol", "triglycerides", "status", "timestamp"]).to_csv("labs.csv", index=False)


# -------------------------------
# Load ML Models
# -------------------------------
diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))
cancer_model = pickle.load(open("breast_cancer_model.pkl", "rb"))
heart_model = pickle.load(open("heart_attack_model.pkl", "rb"))

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def home():
    return render_template("login.html")
@app.route("/login", methods=["POST"])
def login():
    role = request.form["role"]
    username = request.form["username"]
    password = request.form.get("password")  # Only required for non-patients

    # ---------------------------------------------------
    # 1. PATIENT LOGIN (NO PASSWORD)
    # ---------------------------------------------------
    if role == "patient":
        session["username"] = username
        session["role"] = "patient"

        # Assign a patient ID if new
        if "patient_id" not in session:
            session["patient_id"] = f"PT-{np.random.randint(1000,9999)}"

        return redirect(url_for("dashboard"))

    # ---------------------------------------------------
    # 2. OTHER ROLES MUST EXIST IN THE USER DICTIONARY
    # ---------------------------------------------------
    if username not in users:
        return render_template("login.html", error="User does not exist.")

    user = users[username]

    # Check role is correct
    if user["role"] != role:
        return render_template("login.html", error="Selected role does not match the username.")

    # Check password (required)
    if user["password"] != password:
        return render_template("login.html", error="Invalid password.")

    # Login success
    session["username"] = username
    session["role"] = user["role"]

    return redirect(url_for("dashboard"))

@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("home"))

    role = session["role"]

    # Redirect based on role
    if role == "doctor":
        return redirect("/doctor")
    elif role == "nurse":
        return redirect("/nurse")
    elif role == "labtech":
        return redirect("/lab")
    
    # Only PATIENTS use dashboard.html
    return render_template(
        "dashboard.html",
        role="patient",
        username=session["username"]
    )

@app.route("/predict", methods=["POST"])
def predict():
    disease = request.form.get("disease")

    # def decode_feature_values(feature_dict):
    #     # Mappings used in models
    #     sex_map_rev = {1: "Male", 0: "Female"}
    #     diet_map_rev = {2: "Healthy", 1: "Average", 0: "Unhealthy"}
    #     smoking_map_rev = {1: "Yes", 0: "No"}

    #     readable = {}

    #     for key, value in feature_dict.items():
    #         if key == "Sex":
    #             readable[key] = sex_map_rev.get(value, value)
    #         elif key == "Diet":
    #             readable[key] = diet_map_rev.get(value, value)
    #         elif key == "Smoking":
    #             readable[key] = smoking_map_rev.get(value, value)
    #         else:
    #             readable[key] = value

    #     return readable
    
    if disease == "diabetes":
        # Diabetes model expects 8 features
        # Common features: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level

        feature_dict = {
            'gender': float(request.form.get("gender", 0)),  # 0=Female, 1=Male
            'age': float(request.form.get("age", 50)),
            'hypertension': float(request.form.get("hypertension", 0)),
            'heart_disease': float(request.form.get("heart_disease", 0)),
            'smoking_history': float(request.form.get("smoking_history", 0)),
            'bmi': float(request.form.get("bmi", 25)),
            'HbA1c_level': float(request.form.get("hba1c", 5.5)),
            'blood_glucose_level': float(request.form.get("glucose", 100))
        }
        
        features_df = pd.DataFrame([feature_dict])
        prediction = diabetes_model.predict(features_df)[0]
        result = "Diabetes Risk: " + ("High ⚠️" if prediction == 1 else "Low ✅")

    elif disease == "cancer":
        feature_dict = {
            'radius_mean': float(request.form.get("radius_mean")),
            'texture_mean': float(request.form.get("texture_mean")),
            'perimeter_mean': float(request.form.get("perimeter_mean")),
            'area_mean': float(request.form.get("area_mean")),
            'smoothness_mean': float(request.form.get("smoothness_mean")),
            'compactness_mean': float(request.form.get("compactness_mean", 0.1)),
            'concavity_mean': float(request.form.get("concavity_mean", 0.08)),
            'concave points_mean': float(request.form.get("concave_points_mean", 0.05)),
            'symmetry_mean': float(request.form.get("symmetry_mean", 0.18)),
            'fractal_dimension_mean': float(request.form.get("fractal_dimension_mean", 0.06)),
            'radius_se': float(request.form.get("radius_se", 0.4)),
            'texture_se': float(request.form.get("texture_se", 1.2)),
            'perimeter_se': float(request.form.get("perimeter_se", 2.8)),
            'area_se': float(request.form.get("area_se", 40)),
            'smoothness_se': float(request.form.get("smoothness_se", 0.007)),
            'compactness_se': float(request.form.get("compactness_se", 0.025)),
            'concavity_se': float(request.form.get("concavity_se", 0.03)),
            'concave points_se': float(request.form.get("concave_points_se", 0.01)),
            'symmetry_se': float(request.form.get("symmetry_se", 0.02)),
            'fractal_dimension_se': float(request.form.get("fractal_dimension_se", 0.003)),
            'radius_worst': float(request.form.get("radius_worst", 16)),
            'texture_worst': float(request.form.get("texture_worst", 25)),
            'perimeter_worst': float(request.form.get("perimeter_worst", 107)),
            'area_worst': float(request.form.get("area_worst", 880)),
            'smoothness_worst': float(request.form.get("smoothness_worst", 0.13)),
            'compactness_worst': float(request.form.get("compactness_worst", 0.25)),
            'concavity_worst': float(request.form.get("concavity_worst", 0.27)),
            'concave points_worst': float(request.form.get("concave_points_worst", 0.11)),
            'symmetry_worst': float(request.form.get("symmetry_worst", 0.29)),
            'fractal_dimension_worst': float(request.form.get("fractal_dimension_worst", 0.08))
        }

        features_df = pd.DataFrame([feature_dict])
        prediction = cancer_model.predict(features_df)[0]
        result = "Breast Cancer Risk: " + ("Cancerous (Malignant) – Needs Medical Attention ⚠️" if prediction == 1 else "Non-cancerous (Benign) – Safe ✅")

    elif disease == "heart":

        # ----- Blood Pressure Parsing -----
        bp = request.form.get("blood_pressure", "120/80")
        if "/" in bp:
            try:
                systolic, diastolic = bp.split("/")
                systolic = float(systolic)
                diastolic = float(diastolic)
            except:
                systolic = 120
                diastolic = 80
        else:
            systolic = 120
            diastolic = 80

        # ----- Encode SEX (Male/Female -> numeric) -----
        sex_map = {"Male": 1, "Female": 0}
        sex_value = sex_map.get(request.form.get("sex"), 1)

        # ----- Encode DIET (Healthy/Average/Unhealthy) -----
        diet_map = {"Healthy": 2, "Average": 1, "Unhealthy": 0}
        diet_value = diet_map.get(request.form.get("diet"), 1)

        # ----- Build Feature Dictionary -----
        feature_dict = {
            "Age": float(request.form.get("age")),
            "Sex": sex_value,
            "Cholesterol": float(request.form.get("cholesterol")),
            "Heart Rate": float(request.form.get("heart_rate")),
            "Diabetes": float(request.form.get("diabetes")),
            "Family History": float(request.form.get("family_history")),
            "Smoking": float(request.form.get("smoking")),
            "Obesity": float(request.form.get("obesity")),
            "Alcohol Consumption": float(request.form.get("alcohol")),
            "Exercise Hours Per Week": float(request.form.get("exercise_hours")),
            "Diet": diet_value,
            "Previous Heart Problems": float(request.form.get("previous_heart")),
            "Medication Use": float(request.form.get("medication")),
            "Stress Level": float(request.form.get("stress")),
            "Sedentary Hours Per Day": float(request.form.get("sedentary_hours")),
            "Income": float(request.form.get("income")),
            "BMI": float(request.form.get("bmi")),
            "Triglycerides": float(request.form.get("triglycerides")),
            "Physical Activity Days Per Week": float(request.form.get("physical_days")),
            "Sleep Hours Per Day": float(request.form.get("sleep_hours")),
            "Systolic_BP": systolic,
            "Diastolic_BP": diastolic
        }

        # ----- Convert to DataFrame -----
        features_df = pd.DataFrame([feature_dict])

        # ----- Reorder Columns -----
        features_df = features_df[heart_model.feature_names_in_]

        # ----- Prediction -----
        prediction = heart_model.predict(features_df)[0]

        result = "Heart Attack Risk: " + (
            "High Risk — Needs Medical Attention ⚠️" if prediction == 1
            else "Low Risk — Keep Maintaining Healthy Habits ✅"
        )

    else:
        result = "Invalid disease type."
    

    # decoded = decode_feature_values(feature_dict)

    # formatted_features = "<ul>"
    # for k, v in decoded.items():
    #     formatted_features += f"<li><b>{k.replace('_', ' ')}</b>: {v}</li>"
    # formatted_features += "</ul>"

    # Create a unique patient ID
    patient_id = f"PAT{datetime.now().strftime('%Y%m%d%H%M%S')}"

        # SAVE TO CSV
    log = pd.read_csv("predictions.csv")

    new_row = {
        "patient_id": session["patient_id"],   # NEW
        "username": session.get("username", ""),
        "disease": disease,
        "prediction": result,
        "features": str(feature_dict),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    log = pd.concat([log, pd.DataFrame([new_row])], ignore_index=True)
    log.to_csv("predictions.csv", index=False)


    return render_template("result.html", result=result, patient_id=patient_id)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

# ================================================================
# DOCTOR DASHBOARD
# ================================================================
@app.route("/doctor")
def doctor_dashboard():
    doctor = users[session["username"]]
    specialty = doctor["specialty"]

    # Load all data
    preds = pd.read_csv("predictions.csv")
    vitals = pd.read_csv("vitals.csv")
    labs = pd.read_csv("labs.csv")

    # FILTER predictions by specialty
    preds = preds[preds["disease"] == specialty]

    # Get all patient IDs relevant to this doctor
    relevant_patients = preds["patient_id"].unique().tolist()

    # FILTER vitals to show only those belonging to relevant patients
    vitals = vitals[vitals["patient_id"].isin(relevant_patients)]

    # FILTER labs in the same way
    labs = labs[labs["patient_id"].isin(relevant_patients)]

    return render_template(
        "doctor_dashboard.html",
        specialty=specialty,
        predictions=preds,
        vitals=vitals,
        labs=labs
    )


# ================================================================
# NURSE DASHBOARD
# ================================================================
@app.route("/nurse")
def nurse_dashboard():
    vitals = pd.read_csv("vitals.csv")
    return render_template("nurse_dashboard.html", vitals=vitals)


@app.route("/save_vitals", methods=["POST"])
def save_vitals():
    patient_id = request.form["patient_id"]

    # Load predictions to verify patient existence
    predictions = pd.read_csv("predictions.csv")

    if patient_id not in predictions["patient_id"].values:
        return render_template("nurse_dashboard.html",
                               vitals=pd.read_csv("vitals.csv"),
                               error="❌ Patient ID does not exist. Please enter a valid patient.")

    df = pd.read_csv("vitals.csv")
    
    # Get patient name from predictions
    username = predictions[predictions["patient_id"] == patient_id]["username"].values[0]

    df.loc[len(df)] = [
        patient_id,
        request.form["blood_pressure"],
        request.form["heart_rate"],
        request.form["bmi"],
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ]

    df.to_csv("vitals.csv", index=False)
    return redirect("/nurse")



# ================================================================
# LAB DASHBOARD
# ================================================================
@app.route("/lab")
def lab_dashboard():
    labs = pd.read_csv("labs.csv")
    return render_template("lab_dashboard.html", labs=labs)


@app.route("/save_labs", methods=["POST"])
def save_labs():
    patient_id = request.form["patient_id"]

    # Load predictions to verify patient existence
    predictions = pd.read_csv("predictions.csv")

    if patient_id not in predictions["patient_id"].values:
        return render_template("lab_dashboard.html",
                               labs=pd.read_csv("labs.csv"),
                               error="❌ Patient ID does not exist. Please enter a valid patient.")

    df = pd.read_csv("labs.csv")

    # Get patient name
    username = predictions[predictions["patient_id"] == patient_id]["username"].values[0]

    df.loc[len(df)] = [
        patient_id,
        request.form["glucose"],
        request.form["hba1c"],
        request.form["cholesterol"],
        request.form["triglycerides"],
        request.form["status"],
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ]

    df.to_csv("labs.csv", index=False)
    return redirect("/lab")


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
