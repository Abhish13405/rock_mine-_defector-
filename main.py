import streamlit as st
import numpy as np
import pickle
import time

# Load model
loaded_model = pickle.load(open("sonar_model.sav", "rb"))

# Page config
st.set_page_config(
    page_title="Sonar Rock vs Mine AI",
    page_icon="",
    layout="wide"
)

# Title
st.title(" Sonar Rock vs Mine Prediction System")
st.subheader("AI Powered Underwater Object Detection")

st.markdown("---")

# Sidebar
st.sidebar.title("Developer")
st.sidebar.write("Abhishek Kushwaha")
st.sidebar.markdown("---")
st.sidebar.write("🛠 Python | ML | Streamlit")

# Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset", "208")
col2.metric("Features", "60")
col3.metric("Accuracy", "83%")
col4.metric("Model", "Logistic Regression")

st.markdown("---")

# Input mode selection
mode = st.radio(
    "Choose Input Method",
    [" Upload CSV", "Manual Input", "Demo Data"]
)

input_array = None

# ---------------- CSV Upload ----------------
if mode == "Upload CSV":

    uploaded_file = st.file_uploader("Upload CSV file (60 features per row)", type=["csv"])

    if uploaded_file is not None:
        input_array = np.loadtxt(uploaded_file, delimiter=",")
        st.success("File loaded successfully!")

# ---------------- Manual Input ----------------
elif mode == "Manual Input":

    st.write("Enter 60 values (0 to 1)")

    raw_input = st.text_area("Paste 60 comma-separated values")

    if raw_input:
        try:
            input_data = [float(x) for x in raw_input.split(",")]

            if len(input_data) != 60:
                st.error("Please enter exactly 60 values!")
            else:
                input_array = np.array(input_data).reshape(1, -1)

        except:
            st.error(" Invalid input format!")

# ---------------- Demo Data ----------------
elif mode == "Demo Data":

    if st.button("Generate Random Sample"):
        input_array = np.random.rand(1, 60)
        st.success("Demo data generated!")

# ---------------- Prediction ----------------
st.markdown("---")

if input_array is not None:

    if st.button(" Predict Object", use_container_width=True):

        with st.spinner("Analyzing Sonar Signals..."):
            time.sleep(2)

        prediction = loaded_model.predict(input_array)

        st.markdown("---")
        st.subheader("Prediction Result")

        # If probability available
        try:
            proba = loaded_model.predict_proba(input_array)
            confidence = np.max(proba) * 100
        except:
            confidence = None

        if prediction[0] == "R":

            st.success("ROCK DETECTED")

            st.write("### Analysis Report")
            st.write(" Object Type: Rock")
            st.write(" Threat Level: Low")
            st.write(" Navigation: Safe")

        else:

            st.error(" MINE DETECTED")

            st.write("### Analysis Report")
            st.write("⚠ Object Type: Mine")
            st.write("⚠ Threat Level: High")
            st.write("⚠ Navigation: Dangerous")

        if confidence:
            st.info(f" Model Confidence: {confidence:.2f}%")

        st.balloons()

else:
    st.warning("Please provide input first ")

st.markdown("---")

# Model stats
st.subheader(" Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "83%")
c2.metric("Precision", "84%")
c3.metric("Recall", "82%")
c4.metric("F1 Score", "83%")

st.markdown("---")

st.caption("🚢 Sonar AI Detection System | Built with Python  Streamlit + ML \n By abhishek kushwaha Ml Engineer" )
# py -3.12 -m streamlit run main.py