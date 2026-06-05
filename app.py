from flask import Flask, render_template, request, session
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = "iris_secret_key"

model = pickle.load(open("model.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

@app.route("/")
def home():

    if "history" not in session:
        session["history"] = []

    return render_template(
    "index.html",
    history=session.get("history", []),
    prediction_text=None,
    setosa=0,
    versicolor=0,
    virginica=0
)

@app.route("/predict", methods=["POST"])
def predict():

    sepal_length = float(request.form["sepal_length"])
    sepal_width = float(request.form["sepal_width"])
    petal_length = float(request.form["petal_length"])
    petal_width = float(request.form["petal_width"])

    features = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(features)

    species = label_encoder.inverse_transform(prediction)[0]

    probs = model.predict_proba(features)[0]

    setosa_prob = round(probs[0] * 100, 2)
    versicolor_prob = round(probs[1] * 100, 2)
    virginica_prob = round(probs[2] * 100, 2)

    history = session.get("history", [])

    history.insert(0, species)

    history = history[:5]

    session["history"] = history

    return render_template(
        "index.html",
        prediction_text=species,
        setosa=setosa_prob,
        versicolor=versicolor_prob,
        virginica=virginica_prob,
        history=history
    )

if __name__ == "__main__":
    app.run(debug=True)