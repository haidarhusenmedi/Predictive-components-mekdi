import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Hardware Maintenance AI", page_icon="⚙️", layout="centered")

# ==========================================
# 1. LOAD MODEL BACKEND
# ==========================================
try:
    with open('rf_hardware_model.pkl', 'rb') as f: model_rf = pickle.load(f)
    with open('scaler_hardware.pkl', 'rb') as f: scaler = pickle.load(f)
except FileNotFoundError:
    st.error("⚠️ Error: File .pkl tidak ditemukan di GitHub!")
    st.stop()

# ==========================================
# 2. ANTARMUKA (UI)
# ==========================================
st.title('⚙️ Predictive Maintenance AI')
st.markdown('Sistem cerdas untuk mendeteksi dini potensi kerusakan komponen hardware telekomunikasi berdasarkan metrik sensor.')

st.markdown("---")
col1, col2 = st.columns(2)
with col1:
    st.metric("Algoritma", "Random Forest (Pruned)")
with col2:
    st.metric("Akurasi Evaluasi", "84.0%", delta="Sensitivitas Tinggi")
st.markdown("---")

st.header('Masukkan 4 Parameter Sensor:')
c1, c2 = st.columns(2)
with c1:
    air_temp = st.number_input('1. Suhu Lingkungan (Kelvin)', min_value=200.0, max_value=400.0, value=298.0)
    process_temp = st.number_input('2. Suhu Komponen (Kelvin)', min_value=200.0, max_value=400.0, value=308.0)
with c2:
    rpm = st.number_input('3. Kecepatan Putaran Fan (RPM)', min_value=1100, max_value=3000, value=1500)
    wear = st.number_input('4. Durasi Pemakaian (Menit)', min_value=0, max_value=300, value=100)

# ==========================================
# 3. LOGIKA PREDIKSI
# ==========================================
if st.button('Cek Status Hardware 🔍'):
    # Standarisasi input
    X_input = np.array([[air_temp, process_temp, rpm, wear]])
    X_scaled = scaler.transform(X_input)
    
    # Prediksi
    pred = model_rf.predict(X_scaled)
    proba = model_rf.predict_proba(X_scaled)[0]
    
    st.markdown("---")
    st.subheader("💡 Hasil Analisis Sistem:")
    
    if pred[0] == 1:
        yakin = proba[1] * 100
        st.error("⚠️ **STATUS: RAWAN RUSAK (MACHINE FAILURE)**")
        st.write(f"Sistem mendeteksi pola anomali overheat/wear dengan tingkat keyakinan **{yakin:.1f}%**. Segera lakukan perbaikan perangkat!")
        st.progress(int(yakin))
    else:
        yakin = proba[0] * 100
        st.success("✅ **STATUS: NORMAL (AMAN)**")
        st.write(f"Parameter metrik menunjukkan hardware beroperasi dengan stabil. Tingkat keyakinan AI: **{yakin:.1f}%**.")
        st.progress(int(yakin))
