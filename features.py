import pickle

model = pickle.load(open("heart_attack_model.pkl", "rb"))
print(model.feature_names_in_)
