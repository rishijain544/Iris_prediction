import pickle

model = pickle.load(open("model.pkl", "rb"))

print("Model Type:", type(model))

print("Has multi_class:", hasattr(model, "multi_class"))

if not hasattr(model, "multi_class"):
    model.multi_class = "ovr"

print("Has multi_class now:", hasattr(model, "multi_class"))

print(model.predict([[5.1, 3.5, 1.4, 0.2]]))

print(model.predict_proba([[5.1, 3.5, 1.4, 0.2]]))