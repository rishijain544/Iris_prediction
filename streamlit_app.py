import streamlit as st
import pickle
import pandas as pd

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="IrisAI Dashboard",
    page_icon="🌸",
    layout="wide"
)

# ----------------------------
# LOAD MODEL
# ----------------------------

model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# Fix missing multi_class attribute
if not hasattr(model, "multi_class"):
    model.multi_class = "ovr"

# ----------------------------
# SESSION STATE
# ----------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# ----------------------------
# CUSTOM CSS
# ----------------------------

st.markdown("""
<style>

.stApp{
    background:linear-gradient(135deg,#0f172a,#1e293b);
}

h1,h2,h3,h4{
    color:white;
}

.block-container{
    padding-top:2rem;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------
# HEADER
# ----------------------------

st.title("🌸 IrisAI Dashboard")
st.write(
    "AI-Powered Iris Flower Classification using Logistic Regression"
)

# ----------------------------
# DATASET INSIGHTS
# ----------------------------

st.subheader("📊 Dataset Insights")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Samples", "150")

with c2:
    st.metric("Features", "4")

with c3:
    st.metric("Classes", "3")

with c4:
    st.metric("Accuracy", "96%")

st.divider()

# ----------------------------
# MAIN LAYOUT
# ----------------------------

left, right = st.columns([2,1])

# ----------------------------
# LEFT PANEL
# ----------------------------
with left:

    st.subheader("🌼 Enter Flower Measurements")

    sl = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        value=0.0,
        step=0.1,
        format="%.2f"
    )

    sw = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        value=0.0,
        step=0.1,
        format="%.2f"
    )

    pl = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        value=0.0,
        step=0.1,
        format="%.2f"
    )

    pw = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        value=0.0,
        step=0.1,
        format="%.2f"
    )

    predict_btn = st.button(
        "🚀 Analyze Flower",
        use_container_width=True
    )

# ----------------------------
# RIGHT PANEL
# ----------------------------

with right:

    st.subheader("📖 Feature Guide")

    st.info("""
    🌿 Sepal Length → Outer leaf length

    🌿 Sepal Width → Outer leaf width

    🌿 Petal Length → Flower petal length

    🌿 Petal Width → Flower petal width
    """)

# ----------------------------
# PREDICTION
# ----------------------------
if predict_btn:

    if sl == 0 and sw == 0 and pl == 0 and pw == 0:
        st.warning("⚠️ Please enter flower measurements.")
        st.stop()

    features = [[sl, sw, pl, pw]]

    # Safe Probability Calculation
    try:
        probs = model.predict_proba(features)[0]
        prediction = model.predict(features)[0]
        result = le.inverse_transform([prediction])[0]
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        probs = [0.0, 0.0, 0.0]
        result = "Unknown"

    # History
    st.session_state.history.insert(0, result)

    if len(st.session_state.history) > 5:
        st.session_state.history.pop()

    # Result
    st.success(f"🌸 Predicted Species: {result}")

    # Species Image

    if "setosa" in result.lower():

        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/a/a7/Irissetosa1.jpg",
            caption="Iris Setosa",
            width=300
        )

    elif "versicolor" in result.lower():

        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
            caption="Iris Versicolor",
            width=300
        )

    else:

        st.image(
            "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg",
            caption="Iris Virginica",
            width=300
        )

    # Confidence Scores

    st.subheader("🎯 Confidence Scores")

    species = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    for i, name in enumerate(species):

        score = float(probs[i])

        st.write(
            f"**{name}** : {score * 100:.2f}%"
        )

        st.progress(score)

    # Probability Chart

    st.subheader("📈 Probability Analysis")

    prob_df = pd.DataFrame({

        "Species": species,

        "Probability (%)": [
            probs[0] * 100,
            probs[1] * 100,
            probs[2] * 100
        ]

    })

    st.bar_chart(
        prob_df.set_index("Species")
    )

    # Highest Confidence

    st.metric(
        "Highest Confidence",
        f"{max(probs)*100:.2f}%"
    )

# ----------------------------
# HISTORY
# ----------------------------

st.divider()

st.subheader("🕒 Recent Predictions")

if st.session_state.history:

    for item in st.session_state.history:

        st.write(f"🌿 {item}")

else:

    st.info("No predictions made yet")

# ----------------------------
# FOOTER
# ----------------------------

st.divider()

st.caption(
    "Built with Streamlit • Scikit-Learn • Logistic Regression"
)