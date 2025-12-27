
import pickle

# Load models
diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))
cancer_model = pickle.load(open("breast_cancer_model.pkl", "rb"))
heart_model = pickle.load(open("heart_attack_model.pkl", "rb"))

print("=== DIABETES MODEL ===")
try:
    print(f"Expected features: {diabetes_model.n_features_in_}")
    if hasattr(diabetes_model, 'feature_names_in_'):
        print(f"Feature names: {list(diabetes_model.feature_names_in_)}")
except:
    print("Could not extract feature info")

print("\n=== CANCER MODEL ===")
try:
    print(f"Expected features: {cancer_model.n_features_in_}")
    if hasattr(cancer_model, 'feature_names_in_'):
        print(f"Feature names: {list(cancer_model.feature_names_in_)}")
except:
    print("Could not extract feature info")

print("\n=== HEART MODEL ===")
try:
    print(f"Expected features: {heart_model.n_features_in_}")
    if hasattr(heart_model, 'feature_names_in_'):
        print(f"Feature names: {list(heart_model.feature_names_in_)}")
except:
    print("Could not extract feature info")
