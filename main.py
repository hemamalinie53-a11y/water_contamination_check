import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(page_title="Water Quality Predictor", page_icon="💧", layout="wide")

# --- MODEL LOADING ---
@st.cache_resource
def load_water_model():
    path = 'models/water_model.pkl'
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_water_model()

# --- HEADER ---
st.title("💧 Water Contamination Prediction")
st.markdown("Use this AI-powered tool to analyze water safety based on chemical and physical parameters.")
st.divider()

# --- INPUT SECTION ---
with st.form("prediction_form"):
    st.subheader("📋 Enter Water Parameters")
    
    # Organize inputs into three logical columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🧪 Basic Chemistry")
        ph = st.slider('pH Level', 0.0, 14.0, 7.0, help="Neutral is 7.0")
        hardness = st.number_input('Hardness (mg/L)', 40.0, 350.0, 150.0)
        solids = st.number_input('Total Dissolved Solids (ppm)', 300.0, 60000.0, 20000.0)

    with col2:
        st.markdown("### 🛡️ Disinfectants & Minerals")
        chloramines = st.number_input('Chloramines (ppm)', 0.0, 15.0, 7.0)
        sulfate = st.number_input('Sulfate (mg/L)', 100.0, 500.0, 300.0)
        conductivity = st.number_input('Conductivity (μS/cm)', 100.0, 800.0, 400.0)

    with col3:
        st.markdown("### 🧬 Organic Content")
        organic_carbon = st.number_input('Organic Carbon (ppm)', 0.0, 30.0, 10.0)
        trihalomethanes = st.number_input('Trihalomethanes (μg/L)', 0.0, 130.0, 60.0)
        turbidity = st.slider('Turbidity (NTU)', 0.0, 7.0, 3.5)

    # Submit button for the form
    submit_btn = st.form_submit_button("Analyze Water Sample")

# --- PREDICTION LOGIC ---
if submit_btn:
    if model:
        # Prepare the input DataFrame
        input_data = {
            'ph': ph, 'Hardness': hardness, 'Solids': solids,
            'Chloramines': chloramines, 'Sulfate': sulfate,
            'Conductivity': conductivity, 'Organic_carbon': organic_carbon,
            'Trihalomethanes': trihalomethanes, 'Turbidity': turbidity
        }
        input_df = pd.DataFrame(input_data, index=[0])

        # Prediction
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
        confidence = np.max(prediction_proba) * 100

        # --- RESULTS DISPLAY ---
        st.divider()
        st.subheader("Prediction Result")
        
        res_col1, res_col2 = st.columns([2, 1])

        with res_col1:
            if prediction[0] == 1:
                st.success("### ✅ Result: Potable (Safe to drink)")
                st.write("The chemical concentrations in this sample appear to be within safe consumption limits.")
            else:
                st.error("### ⚠️ Result: Contaminated (Unsafe to drink)")
                st.write("Warning: High levels of certain parameters suggest this water is unsafe for consumption.")
        
        with res_col2:
            st.metric(label="Model Confidence", value=f"{confidence:.2f}%")
            
        # Display the input table for reference
        with st.expander("View Input Data Details"):
            st.table(input_df)
    else:
        st.error("Prediction failed because the model is not loaded.")