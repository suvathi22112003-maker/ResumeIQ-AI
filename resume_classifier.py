

import streamlit as st
import joblib

st.set_page_config(
    page_title="Smart AI Resume Classification",
    page_icon="📄"
)

st.title("Smart AI Resume Classification")
st.subheader("AI-Based Resume Screening System")

try:
    model = joblib.load("resume_model.pkl")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

resume = st.text_area(
    "Paste Your Resume Details",
    placeholder="Enter your Python, Java, SQL skills..."
)

if st.button("Predict Job Role"):

    if resume.strip():

        prediction = model.predict([resume])

        st.success(f"Predicted Job Role: {prediction[0]}")

    else:
        st.warning("Please enter your resume details!")
