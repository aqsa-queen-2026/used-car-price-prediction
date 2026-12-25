import streamlit as st
import pandas as pd
import joblib

# model aur data sirf ek baar load hon
@st.cache_resource
def load_model():
    return joblib.load("models/car_price_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data/clean_cars.csv")

model = load_model()
df = load_data()

# dropdown ki list banane wala function
def options(data, column):
    return sorted(data[column].unique())

st.title("Used Car Price Prediction")

make = st.selectbox("Company", options(df, "make"))
# sirf selected company ke models dikhao
car_model = st.selectbox("Model", options(df[df["make"] == make], "model"))

year = st.number_input("Year", 1990, 2022, 2018)
engine = st.number_input("Engine (cc)", 600, 6000, 1300)
mileage = st.number_input("Mileage (km)", 100, 500000, 50000)

body = st.selectbox("Body type", options(df, "body"))
transmission = st.selectbox("Transmission", options(df, "transmission"))
fuel = st.selectbox("Fuel", options(df, "fuel"))
assembly = st.selectbox("Assembly", options(df, "assembly"))
city = st.selectbox("City", options(df, "city"))
registered = st.selectbox("Registered in", options(df, "registered"))

if st.button("Predict Price"):
    # user ki values se ek row wali table
    car = pd.DataFrame([{
        "city": city, "assembly": assembly, "body": body,
        "make": make, "model": car_model, "year": year,
        "engine": engine, "transmission": transmission,
        "fuel": fuel, "registered": registered, "mileage": mileage
    }])
    price = model.predict(car)[0]
    st.success(f"Estimated price: PKR {price:,.0f}")
