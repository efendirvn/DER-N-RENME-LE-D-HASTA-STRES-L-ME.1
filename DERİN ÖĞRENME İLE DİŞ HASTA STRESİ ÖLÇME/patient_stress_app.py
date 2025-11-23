# === Importing Libraries ===
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from keras.models import load_model
import pygame

# === Streamlit App Title ===
st.title("🧠 Patient Stress Level Analysis")

# === Upload Excel File ===
uploaded_file = st.file_uploader("📁 Upload the patient Excel file", type=["xlsx"])

# === Check if File is Uploaded ===
if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    st.success("✅ File uploaded successfully!")
    st.write("📊 Preview of the first rows:")
    st.dataframe(df.head())

    # === Load Model and Scaler ===
    model = load_model("model_files/deep_stress_model.h5")  
    scaler = joblib.load("model_files/stress_scaler.pkl")

    # === Preprocess Features ===
    features = df[['BPM', 'SpO2', 'Stress_Index']]
    features_scaled = scaler.transform(features)

    # === Model Prediction ===
    prediction = model.predict(features_scaled)
    stress_levels = np.argmax(prediction, axis=1)
    df["Predicted_Stress_Level"] = stress_levels
    df["Stress_Label"] = df["Predicted_Stress_Level"].map({0: "Low", 1: "Medium", 2: "High"})

    # === Select Patient by Patient ID ===
    patient_id = st.selectbox("Select Patient ID", df["Patient ID"].unique())
    patient_data = df[df["Patient ID"] == patient_id].iloc[0]

    st.write("### 🧾 Patient Details:")
    st.write({
        "Patient ID": patient_data["Patient ID"],
        "Age": patient_data.get("Age", "N/A"),
        "Country": patient_data.get("Country", "N/A"),
        "BPM": patient_data["BPM"],
        "SpO2": patient_data["SpO2"],
        "Stress_Index": patient_data["Stress_Index"],
        "Predicted Stress": patient_data["Stress_Label"]
    })

    # === Show Warning Message Based on Stress Level ===
    stress = patient_data["Stress_Label"]
    if stress == "High":
        st.error("⚠️ Alert: High stress level! Monitor patient for 30 seconds.")
        duration = 30
    elif stress == "Medium":
        st.warning("🔶 Notice: Medium stress level, monitor for 20 seconds.")
        duration = 20
    else:
        st.success("✅ Stable: Low stress level, monitor for 10 seconds.")
        duration = 10

    st.markdown(f"⏳ **Monitoring Duration: {duration} seconds**")

    # === Stress Waveform Visualization ===
    st.subheader("📈 Stress Waveform")
    patient_wave = df[df["Patient ID"] == patient_id]["Stress_Index"].values
    fig, ax = plt.subplots()
    ax.plot(patient_wave, marker='o', linestyle='-', alpha=0.7, color='blue', label="Stress Wave")
    ax.set_xlabel("Time / Sample")
    ax.set_ylabel("Stress Index")
    ax.set_title(f"Stress Wave for Patient {patient_id}")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # === Play Alarm Based on Stress Level ===
    st.subheader("🔔 Play Alarm Based on Stress Level")
    if st.button("Play Alarm"):
        pygame.mixer.init()
        if stress == "High":
            pygame.mixer.music.load("sound/alarm_high.wav")
        elif stress == "Medium":
            pygame.mixer.music.load("sound/alarm_medium.wav")
        else:
            pygame.mixer.music.load("sound/alarm_low.wav")
        pygame.mixer.music.play()
