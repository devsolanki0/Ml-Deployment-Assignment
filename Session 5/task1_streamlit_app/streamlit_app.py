from pathlib import Path
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Bike Price Predictor")


@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "models" / "bike_price_v1.joblib"
    return joblib.load(model_path)


model = load_model()

st.title("Used Bike Price Estimator")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", min_value=0, max_value=30, value=4, step=1)
    power = st.number_input("Engine capacity (cc)", min_value=50, max_value=2000, value=150, step=10)
    brand = st.number_input("Brand code", min_value=0, max_value=20, value=2, step=1)
with col2:
    kms_driven = st.number_input("Kilometers driven", min_value=0, max_value=300000, value=32000, step=500)
    owner = st.number_input("Owner number", min_value=1, max_value=5, value=1, step=1)

if st.button("Predict"):
    features = np.array([[age, kms_driven, power, owner, brand]])
    price = float(model.predict(features)[0])
    st.metric("Estimated Price", f"₹{price:,.0f}")
