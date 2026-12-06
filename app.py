"""
Streamlit application for Laptop Price Prediction.
Run train_model.py first, then: streamlit run app.py
"""

# STEP 1: IMPORTING REQUIRED LIBRARIES
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# STEP 2: LOADING THE SAVED MODEL
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "laptop_price_model.joblib"

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻")
st.title("💻 Laptop Price Predictor")
st.write("Enter the laptop specifications to estimate its price.")

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python train_model.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
options = bundle["options"]

def select_feature(label, column, default):
    values = options.get(column, [])
    if not values:
        return default
    return st.selectbox(label, values)

# STEP 3: COLLECTING LAPTOP SPECIFICATIONS
with st.form("laptop_details"):
    left, right = st.columns(2)

    with left:
        company = select_feature("Brand", "Company", "Dell")
        laptop_type = select_feature("Laptop Type", "TypeName", "Notebook")
        cpu = select_feature("Processor", "Cpu", "Intel Core i5")
        ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
        gpu = select_feature("GPU", "Gpu", "Intel")

    with right:
        os_name = select_feature("Operating System", "OpSys", "Windows 10")
        weight = st.number_input("Weight (kg)", 0.5, 5.0, 2.0, 0.1)
        screen_size = st.number_input("Screen size (inches)", 10.0, 20.0, 15.6, 0.1)
        resolution = st.selectbox(
            "Screen resolution",
            ["1366x768", "1600x900", "1920x1080", "1920x1200",
             "2160x1440", "2256x1504", "2304x1440", "2400x1600",
             "2560x1440", "2560x1600", "2880x1800", "3200x1800", "3840x2160"],
            index=2
        )
        touchscreen = st.checkbox("Touchscreen")
        ips = st.checkbox("IPS display")

    st.subheader("Storage")
    c1, c2 = st.columns(2)
    with c1:
        ssd = st.selectbox("SSD (GB)", [0, 128, 256, 512, 1024, 2048], index=2)
        hdd = st.selectbox("HDD (GB)", [0, 500, 1024, 2048], index=0)
    with c2:
        flash = st.selectbox("Flash / eMMC (GB)", [0, 32, 64, 128, 256, 512], index=0)
        hybrid = st.selectbox("Hybrid storage (GB)", [0, 500, 1024, 2000], index=0)

    predict_button = st.form_submit_button("Predict Price")

# STEP 4: FEATURE ENGINEERING FOR USER INPUT
if predict_button:
    x_resolution, y_resolution = map(int, resolution.split("x"))
    ppi = np.sqrt(x_resolution**2 + y_resolution**2) / screen_size

    input_row = {
        "Company": company,
        "TypeName": laptop_type,
        "Cpu": cpu,
        "Ram": ram,
        "Gpu": gpu,
        "OpSys": os_name,
        "Weight": weight,
        "Touchscreen": int(touchscreen),
        "Ips": int(ips),
        "PPI": ppi,
        "SSD_GB": ssd,
        "HDD_GB": hdd,
        "Flash_GB": flash,
        "Hybrid_GB": hybrid
    }

    input_df = pd.DataFrame([input_row]).reindex(
        columns=bundle["feature_columns"]
    )

    # STEP 5: PREDICTING LAPTOP PRICE
    predicted_log_price = model.predict(input_df)[0]
    predicted_price = max(0, float(np.expm1(predicted_log_price)))
    st.success(f"Estimated laptop price: ₹{predicted_price:,.0f}")

# STEP 6: DISPLAYING MODEL PERFORMANCE INFORMATION
with st.expander("Model information"):
    st.write("Selected model:", bundle["best_model_name"])
    metrics = bundle["metrics"]
    st.write(f"Test R²: {metrics['r2']:.3f}")
    st.write(f"Test MAE: ₹{metrics['mae']:,.0f}")
    st.write(f"Test RMSE: ₹{metrics['rmse']:,.0f}")
