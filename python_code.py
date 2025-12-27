# train_models.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

# -----------------------------
# Helper: Train & Select Best Model
# -----------------------------
def train_and_select(X, y, dataset_name, save_path):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, solver="liblinear"),
        "RandomForest": RandomForestClassifier(),
        "GradientBoosting": GradientBoostingClassifier(),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss")
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    
    for name, model in models.items():
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', model)
        ])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{dataset_name} | {name} Accuracy: {acc:.4f}")
        
        if acc > best_score:
            best_score = acc
            best_model = pipe
            best_name = name

    print(f"\n✅ Best model for {dataset_name}: {best_name} with accuracy {best_score:.4f}\n")

    # Save best model
    pickle.dump(best_model, open(save_path, "wb"))
    print(f"Model saved: {save_path}\n")
    return best_model


# -----------------------------
# 1. BREAST CANCER DATA
# -----------------------------
breast_cancer_data = pd.read_csv("breast_cancer_data.csv")
# Drop ID & unnamed
breast_cancer_data = breast_cancer_data.drop(columns=['id','Unnamed: 32'], errors='ignore')

# Encode target: diagnosis (M=1, B=0)
le = LabelEncoder()
breast_cancer_data['diagnosis'] = le.fit_transform(breast_cancer_data['diagnosis'])

X_bc = breast_cancer_data.drop(columns=['diagnosis'])
y_bc = breast_cancer_data['diagnosis']

train_and_select(X_bc, y_bc, "Breast Cancer", "breast_cancer_model.pkl")


# -----------------------------
# 2. DIABETES DATA
# -----------------------------
diabetes_data = pd.read_csv("diabetes_prediction_dataset.csv")

# Encode categorical columns
for col in ["gender","smoking_history"]:
    diabetes_data[col] = LabelEncoder().fit_transform(diabetes_data[col])

X_diab = diabetes_data.drop(columns=['diabetes'])
y_diab = diabetes_data['diabetes']

train_and_select(X_diab, y_diab, "Diabetes", "diabetes_model.pkl")

# -----------------------------
# 3. HEART ATTACK DATA
# -----------------------------
heart_attack_data = pd.read_csv("heart_attack_prediction_dataset.csv")

# -----------------------------
# 2. CLEAN BLOOD PRESSURE ( Convert “158/88” → Systolic / Diastolic )
# -----------------------------
def extract_bp(bp):
    try:
        sys, dia = bp.split("/")
        return float(sys), float(dia)
    except:
        return None, None

heart_attack_data["Systolic_BP"], heart_attack_data["Diastolic_BP"] = zip(*heart_attack_data["Blood Pressure"].map(extract_bp))

# IMPORTANT: Drop original BP column
heart_attack_data = heart_attack_data.drop(columns=["Blood Pressure"])

# Drop non-numeric IDs & high-cardinality text columns
drop_cols = ["Patient ID","Country","Continent","Hemisphere"]
heart_attack_data = heart_attack_data.drop(columns=drop_cols, errors='ignore')

# Encode categorical
for col in heart_attack_data.select_dtypes(include='object').columns:
    heart_attack_data[col] = LabelEncoder().fit_transform(heart_attack_data[col])

X_heart = heart_attack_data.drop(columns=['Heart Attack Risk'])
y_heart = heart_attack_data['Heart Attack Risk']

train_and_select(X_heart, y_heart, "Heart Attack", "heart_attack_model.pkl")