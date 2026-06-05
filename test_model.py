import pickle

model = pickle.load(open("model.pkl", "rb"))

print(type(model))
print(model)

print(model.__dict__.keys())