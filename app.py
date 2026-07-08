import streamlit as st
import joblib
import pandas as pd

# Load Model
model = joblib.load("model.pkl")

st.title("🏠 House Price Prediction")

area = st.number_input("Area (sq ft)", min_value=0)

rooms = st.number_input("Number of Rooms", min_value=1)

if st.button("Predict Price"):

    data = pd.DataFrame(
        [[area, rooms]],
        columns=["area", "rooms"]
    )

    prediction = model.predict(data)

    st.success(f"Predicted Price: ₹ {prediction[0]:,.2f}")