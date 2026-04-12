import streamlit as st
import pandas as pd
import joblib
import base64
import matplotlib.pyplot as plt

# ---------- Load Model ----------
model = joblib.load("model.pkl")

# ---------- Background ----------
def set_background(image_path):
    with open(image_path, "rb") as img_file:
        b64_encoded = base64.b64encode(img_file.read()).decode()
        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64_encoded}");
            background-size: cover;
        }}
        .main-container {{
            background-color: rgba(255, 255, 255, 0.90);
            padding: 30px;
            border-radius: 15px;
        }}
        .title {{
            color: #FFD700;
            text-align: center;
            font-size: 36px;
            font-weight: bold;
        }}
        .logo {{
            position: absolute;
            top: 10px;
            left: 20px;
            width: 70px;
        }}
        </style>
        """, unsafe_allow_html=True)

# ---------- Logo ----------
def show_logo(path):
    logo_base64 = base64.b64encode(open(path, "rb").read()).decode()
    st.markdown(f'<img src="data:image/png;base64,{logo_base64}" class="logo">', unsafe_allow_html=True)

# ---------- Apply UI ----------
set_background("background.png")
show_logo("bhel_logo.png")

st.markdown('<div class="title">🔧 Predictive Maintenance System</div>', unsafe_allow_html=True)

# ---------- Sidebar ----------
mode = st.sidebar.radio("📊 Select Mode", ["Single Prediction", "Batch Prediction"])

failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# ---------- Main Container ----------
with st.container():
    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    # ================= SINGLE =================
    if mode == "Single Prediction":

        st.subheader("Adjust Machine Parameters")

        air_temp = st.slider("Air Temperature (K)", 290, 320, 300)
        process_temp = st.slider("Process Temperature (K)", 300, 350, 310)
        rpm = st.slider("Rotational Speed (RPM)", 1000, 3000, 1500)
        torque = st.slider("Torque (Nm)", 0, 100, 40)
        tool_wear = st.slider("Tool Wear (min)", 0, 300, 100)

        if st.button("🔍 Predict Now"):

            input_df = pd.DataFrame([[air_temp, process_temp, rpm, torque, tool_wear]],
                columns=[
                    'Air temperature [K]',
                    'Process temperature [K]',
                    'Rotational speed [rpm]',
                    'Torque [Nm]',
                    'Tool wear [min]'
                ])

            prediction = model.predict(input_df)[0]

            probs = []
            result = ""
            high_risk = False

            for i, est in enumerate(model.estimators_):
                prob = est.predict_proba(input_df)[0][1]
                probs.append(prob)

            for i, val in enumerate(prediction):
                if val == 1:
                    result += f"⚠ {failure_types[i]} detected\n"
                    high_risk = True

            # Alerts
            if high_risk:
                st.error("🚨 HIGH RISK: Immediate maintenance required!")
                st.error(result)
            else:
                st.success("✅ Machine SAFE")

            if max(probs) > 0.7:
                st.warning("⚠ Warning: Failure probability is very high!")

            # Graph
            st.subheader("📊 Failure Probability Chart")
            fig, ax = plt.subplots()
            ax.bar(failure_types, probs)
            ax.set_ylabel("Probability")
            ax.set_title("Failure Risk Levels")
            st.pyplot(fig)

            # Details
            st.subheader("🔍 Detailed Probabilities")
            for i in range(len(failure_types)):
                st.write(f"{failure_types[i]}: {probs[i]:.2f}")

    # ================= BATCH =================
    elif mode == "Batch Prediction":

        uploaded_file = st.file_uploader("📁 Upload CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)

                st.write("Uploaded Data:")
                st.dataframe(df)

                predictions = model.predict(df)

                for i, col in enumerate(failure_types):
                    df[col] = predictions[:, i]

                st.write("Prediction Results:")
                st.dataframe(df)

                # Download
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Results", csv, "results.csv", "text/csv")

            except:
                st.error("⚠ CSV must contain:\nAir temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]")

    st.markdown("</div>", unsafe_allow_html=True)