import streamlit as st
import pickle
import numpy as np

# Page config
st.set_page_config(
    page_title="Multi Disease Prediction System",
    page_icon="🩺",
    layout="wide"
)

# Load models
heart_model = pickle.load(open("heart_disease_model.sav", "rb"))
diabetes_model = pickle.load(open("diabetes_model.sav", "rb"))
parkinsons_model = pickle.load(open("parkinsons_model.sav", "rb"))

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}
.main-title {
    text-align: center;
    font-size: 40px;
    font-weight: 700;
    color: #0d47a1;
}
.sub-title {
    text-align: center;
    font-size: 18px;
    color: gray;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
.predict-btn {
    background: linear-gradient(90deg, #1565c0, #1e88e5);
    color: white;
    border-radius: 8px;
    font-size: 16px;
}
.result-good {
    background-color: #e8f5e9;
    color: #2e7d32;
    padding: 15px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
}
.result-bad {
    background-color: #ffebee;
    color: #c62828;
    padding: 15px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown('<div class="main-title">🩺 Multi Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Heart Disease | Diabetes | Parkinson’s Disease</div>', unsafe_allow_html=True)
st.divider()

# ---------- SIDEBAR ----------
st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/2966/2966487.png",
    width=120
)
st.sidebar.title("Disease Selector")

disease = st.sidebar.radio(
    "Choose Prediction Type",
    ["❤️ Heart Disease", "🩸 Diabetes", "🧠 Parkinson’s Disease"]
)

# ============================= HEART =============================
if disease == "❤️ Heart Disease":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("❤️ Heart Disease Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 1, 120, 45)
        trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

    with col2:
        cp = st.selectbox("Chest Pain Type", [0,1,2,3])
        fbs = st.selectbox("Fasting Blood Sugar > 120", [0,1])
        restecg = st.selectbox("Rest ECG Result", [0,1,2])

    with col3:
        thalach = st.number_input("Max Heart Rate", 60, 220, 150)
        exang = st.selectbox("Exercise Induced Angina", [0,1])
        oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)

    if st.button("🔍 Predict Heart Disease"):
        input_data = np.array([[age, cp, trestbps, chol, fbs, restecg,
                                thalach, exang, oldpeak]])
        pred = heart_model.predict(input_data)[0]

        if pred == 1:
            st.markdown('<div class="result-bad">⚠️ High chance of Heart Disease</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-good">✅ Low risk of Heart Disease</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================= DIABETES =============================
elif disease == "🩸 Diabetes":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🩸 Diabetes Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose Level", 50, 300, 120)
        bp = st.number_input("Blood Pressure", 40, 200, 70)

    with col2:
        skin = st.number_input("Skin Thickness", 0, 100, 20)
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 10.0, 70.0, 25.0)

    with col3:
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 33)

    if st.button("🔍 Predict Diabetes"):
        input_data = np.array([[pregnancies, glucose, bp, skin,
                                insulin, bmi, dpf, age]])
        pred = diabetes_model.predict(input_data)[0]

        if pred == 1:
            st.markdown('<div class="result-bad">⚠️ High chance of Diabetes</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-good">✅ Low risk of Diabetes</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================= PARKINSONS =============================
elif disease == "🧠 Parkinson’s Disease":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("🧠 Parkinson’s Disease Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        fo = st.number_input("MDVP:Fo(Hz)", 50.0, 300.0, 150.0)
        fhi = st.number_input("MDVP:Fhi(Hz)", 50.0, 600.0, 200.0)
        flo = st.number_input("MDVP:Flo(Hz)", 50.0, 300.0, 100.0)

    with col2:
        jitter = st.number_input("Jitter(%)", 0.0, 1.0, 0.01)
        shimmer = st.number_input("Shimmer", 0.0, 5.0, 0.2)
        nhr = st.number_input("NHR", 0.0, 1.0, 0.02)

    with col3:
        hnr = st.number_input("HNR", 0.0, 50.0, 20.0)
        rpde = st.number_input("RPDE", 0.0, 1.0, 0.5)
        dfa = st.number_input("DFA", 0.0, 1.0, 0.7)

    if st.button("🔍 Predict Parkinson’s"):
        input_data = np.array([[fo, fhi, flo, jitter, shimmer,
                                nhr, hnr, rpde, dfa]])
        pred = parkinsons_model.predict(input_data)[0]

        if pred == 1:
            st.markdown('<div class="result-bad">⚠️ High chance of Parkinson’s Disease</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-good">✅ Low risk of Parkinson’s Disease</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
