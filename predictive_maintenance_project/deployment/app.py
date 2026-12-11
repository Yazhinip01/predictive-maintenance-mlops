import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline
# The model sits next to this file
model_path = os.path.join(os.path.dirname(__file__), "best_model.joblib")
model = joblib.load(model_path)

st.title("Engine Predictive Maintenance App")

st.write("""
This application predicts the condition of an engine based on its
operating parameters, including engine speed, oil pressure, fuel
pressure, coolant pressure, and temperature measurements.

Enter the engine sensor measurements below to predict the engine
condition and support proactive maintenance planning, reduce
unexpected equipment failures, and minimize operational downtime.
""")

# Collect engine sensor measurements
engine_rpm = st.number_input("Engine RPM", min_value=0, step=1)

lub_oil_pressure = st.number_input("Lub Oil Pressure", min_value=0.0, step=0.1)

fuel_pressure = st.number_input("Fuel Pressure", min_value=0.0, step=0.1)

coolant_pressure = st.number_input("Coolant Pressure", min_value=0.0, step=0.1)

lub_oil_temp = st.number_input("Lub Oil Temperature", min_value=0.0, step=0.1)

coolant_temp = st.number_input("Coolant Temperature", min_value=0.0, step=0.1)

# Convert the user inputs into a DataFrame
input_data = pd.DataFrame([{
    "Engine rpm": engine_rpm,
    "Lub oil pressure": lub_oil_pressure,
    "Fuel pressure": fuel_pressure,
    "Coolant pressure": coolant_pressure,
    "lub oil temp": lub_oil_temp,
    "Coolant temp": coolant_temp
}])

# Generate the prediction
if st.button("Predict Engine Condition"):
    prediction = model.predict(input_data)[0]

    result = "Maintenance Required" if prediction == 1 else "Normal Engine Condition"

    st.subheader("Prediction Result:")

    if prediction == 1:
        st.warning(f"The model predicts: **{result}**")
    else:
        st.success(f"The model predicts: **{result}**")
