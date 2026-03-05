import streamlit as st
import pandas as pd
import joblib
import base64

# ---------- Load Model ----------
model = joblib.load("model.pkl")

# ---------- Set Full Background ----------
def set_background(image_path):
    with open(image_path, "rb") as img_file:
        b64_encoded = base64.b64encode(img_file.read()).decode()
        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64_encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }}
        .main-container {{
            background-color: rgba(255, 255, 255, 0.90);
            padding: 30px 40px;
            border-radius: 15px;
            margin: 30px auto 20px auto;
        }}
        .animated-title {{
            animation: fadeIn 1.5s ease-in-out;
            color: #FFD700;
            text-align: center;
            font-size: 42px;
            font-weight: bold;
            margin-top: 10px;
            margin-bottom: 0;
        }}
        .section-title {{
            color: #FFD700;
            font-size: 26px;
            font-weight: 600;
            margin: 30px 0 10px 0;
            display: flex;
            align-items: center;
        }}
        .section-title img {{
            width: 28px;
            margin-right: 10px;
        }}
        .logo {{
            position: absolute;
            top: 15px;
            left: 20px;
            width: 75px;
            z-index: 999;
        }}
        @keyframes fadeIn {{
            0% {{ opacity: 0; transform: translateY(-20px); }}
            100% {{ opacity: 1; transform: translateY(0); }}
        }}
        </style>
        """, unsafe_allow_html=True)

# ---------- Show Logo ----------
def show_logo(path):
    logo_base64 = base64.b64encode(open(path, "rb").read()).decode()
    st.markdown(f'<img src="data:image/png;base64,{logo_base64}" class="logo">', unsafe_allow_html=True)

# ---------- Apply UI ----------
set_background("background.png")
show_logo("bhel_logo.png")

# ---------- Title (no gap below) ----------
st.markdown('<div class="animated-title">🔧 Predictive Maintenance System</div>', unsafe_allow_html=True)

# ---------- Mode Selection ----------
mode = st.sidebar.radio("📊 Select Mode", ["Single Prediction", "Batch Prediction (CSV)"])

# ---------- Main App Container ----------
with st.container():
    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    if mode == "Single Prediction":
        st.markdown(
            '<div class="section-title"><img src="https://img.icons8.com/color/48/000000/control-panel.png"/>Adjust Machine Parameters</div>',
            unsafe_allow_html=True)

        temperature = st.slider("Temperature (°C)", 0, 150, 75)
        vibration = st.slider("Vibration (mm/s)", 0.0, 10.0, 2.5)
        load = st.slider("Load (N)", 0, 500, 250)
        pressure = st.slider("Pressure (bar)", 0, 100, 50)
        humidity = st.slider("Humidity (%)", 0, 100, 50)
        operating_hours = st.slider("Operating Hours", 0, 10000, 3000)

        if st.button("🔍 Predict Now"):
            input_df = pd.DataFrame([[temperature, vibration, load, pressure, humidity, operating_hours]],
                                    columns=['temperature', 'vibration', 'load', 'pressure', 'humidity', 'operating_hours'])

            prediction = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]

            if prediction == 1:
                st.error(f"⚠ Machine likely to FAIL\n\n🔴 Confidence: {prob:.2f}")
            else:
                st.success(f"✅ Machine is SAFE\n\n🟢 Confidence: {prob:.2f}")

    elif mode == "Batch Prediction (CSV)":
        st.markdown(
            '<div class="section-title"><img src="https://img.icons8.com/office/40/csv.png"/>Batch Prediction (CSV Upload)</div>',
            unsafe_allow_html=True)

        uploaded_file = st.file_uploader("📁 Upload CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)

                st.markdown(
                    '<div class="section-title"><img src="https://img.icons8.com/fluency/48/spreadsheet.png"/>Uploaded Data</div>',
                    unsafe_allow_html=True)
                st.dataframe(df)

                predictions = model.predict(df)
                probs = model.predict_proba(df)[:, 1]

                result_df = df.copy()
                result_df["Failure_Prediction"] = predictions
                result_df["Confidence"] = probs

                st.markdown(
                    '<div class="section-title"><img src="https://img.icons8.com/color/48/analytics.png"/>Prediction Results</div>',
                    unsafe_allow_html=True)
                st.dataframe(result_df)

                csv = result_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download Results as CSV", csv, "predictions.csv", "text/csv")
            except Exception as e:
                st.error("⚠ Ensure the CSV has correct columns: temperature, vibration, load, pressure, humidity, operating_hours.")

    st.markdown("</div>", unsafe_allow_html=True)