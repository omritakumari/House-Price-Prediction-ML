import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "models" / "house_price_model.pkl"
model = joblib.load(MODEL_PATH)

st.title("🏠 House Price Prediction")
st.write("Enter your house details to estimate its price using Machine Learning.")

st.divider()

st.subheader("House Details")

area = st.number_input("Area (sq. ft.)", min_value=100, max_value=10000, value=2000, step=100)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
age = st.number_input("Age of House (years)", min_value=0, max_value=100, value=5)

if st.button("Predict House Price", type="primary", use_container_width=True):
    input_data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Age": [age]
    })

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")
    st.metric("Estimated House Price", f"₹{prediction:,.2f}")

st.divider()
st.caption("Built with Python, Scikit-learn, Pandas and Streamlit.")
