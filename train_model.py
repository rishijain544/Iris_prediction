import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("iris.csv")

X = df[['SepalLengthCm',
        'SepalWidthCm',
        'PetalLengthCm',
        'PetalWidthCm']]

y = df['Species']

le = LabelEncoder()
y = le.fit_transform(y)

model = LogisticRegression(
    max_iter=1000
)

model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("Model saved successfully")