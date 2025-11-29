import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Prediksi Harga Mobil", page_icon="🚗", layout="centered")

MODEL_PATH = "model_car_price.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model tidak ditemukan. Pastikan file model_car_price.pkl ada di folder aplikasi.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.markdown("<h1 style='text-align:center;'>🚗 Prediksi Harga Mobil</h1>", unsafe_allow_html=True)
st.write("Masukkan spesifikasi mobil untuk mendapatkan estimasi harga berdasarkan data historis.")

# ===========================
# Input User
# ===========================

brand = st.selectbox("Merek Mobil", ["Toyota","Honda","Suzuki","Mitsubishi","Daihatsu","Bmw","Audi","Ford","Chevrolet","Volvo"])

model_name = st.text_input("Model Mobil", "Contoh: Civic, Fortuner, Jazz")

drivewheel = st.selectbox("Sistem Penggerak", ["Fwd", "Rwd", "4wd"])
carbody = st.selectbox("Tipe Bodi Mobil", ["Sedan","Hatchback","Wagon","Suv","Convertible"])
enginelocation = st.selectbox("Letak Mesin", ["Front","Rear"])

st.write("### Spesifikasi Teknis")
enginesize = st.number_input("Ukuran Mesin (cc)", 50, 6000, 1500)
horsepower = st.number_input("Tenaga Mesin (HP)", 40, 400, 100)
curbweight = st.number_input("Berat Mobil (Kg)", 1000, 4000, 1500)
carwidth = st.number_input("Lebar Mobil (Inch)", 60.0, 80.0, 65.0)
wheelbase = st.number_input("Wheelbase (Inch)", 80.0, 130.0, 100.0)
citympg = st.number_input("Efisiensi dalam Kota (MPG)", 5, 40, 20)
highwaympg = st.number_input("Efisiensi Luar Kota (MPG)", 5, 60, 30)

if st.button("Prediksi Harga"):
    input_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name.title(),
        "drivewheel": drivewheel.lower(),
        "carbody": carbody.lower(),
        "enginelocation": enginelocation.lower(),
        "enginesize": enginesize,
        "horsepower": horsepower,
        "curbweight": curbweight,
        "carwidth": carwidth,
        "wheelbase": wheelbase,
        "citympg": citympg,
        "highwaympg": highwaympg
    }])

    pred_usd = model.predict(input_df)[0]
    pred_rp = pred_usd * 16000

    st.success("Prediksi Selesai!")
    st.markdown(
        f"<h2 style='text-align:center;'>Rp {pred_rp:,.0f}</h2>".replace(",", "."),
        unsafe_allow_html=True
    )
