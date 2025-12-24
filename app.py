import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Customer Gender Prediction", page_icon="🧑‍🤝‍🧑")
st.title("🧑‍🤝‍🧑 Customer Gender Prediction App")
st.write("Bu ilova foydalanuvchi ma’lumotlari orqali **Gender** ni bashorat qiladi (Male yoki Female)")

knn_model = joblib.load("knn_customer_model.pkl")
scaler = joblib.load("scaler.pkl")
labelencoder = joblib.load("labelencoder.pkl")

st.sidebar.header("Customer ma'lumotlarini kiriting")

age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=30)
balance = st.sidebar.number_input("Balance", min_value=0.0, value=10000.0)
num_transactions = st.sidebar.number_input("NumTransactions", min_value=0, value=10)
account_tenure = st.sidebar.number_input("AccountTenure (yil)", min_value=0, value=5)
active = st.sidebar.selectbox("Active", [0, 1], index=1)

if st.button("Predict Gender"):
    # Ma’lumotni modelga moslashtirish
    input_data = np.array([[age, balance, num_transactions, account_tenure, active]])
    input_scaled = scaler.transform(input_data)

    # Predict
    pred = knn_model.predict(input_scaled)
    gender_pred = labelencoder.inverse_transform(pred)[0]

    st.success(f"Predicted Gender: **{gender_pred}**")
