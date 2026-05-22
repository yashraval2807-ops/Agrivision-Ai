"""
Page: page_yield_prediction.py
Purpose: Multiple Linear Regression yield prediction.
"""

import streamlit as st
import pandas as pd
from modules.models import predict_yield


CROP_TYPES    = ["Wheat", "Rice", "Maize", "Soybean", "Cotton", "Sugarcane", "Potato", "Tomato"]
SOIL_TYPES    = ["Loamy", "Sandy", "Clay", "Silt", "Peaty", "Chalky", "Saline"]
LEAF_COLORS   = ["Green", "Yellow", "Brown", "Pale Green", "Dark Green", "Reddish"]
GROWTH_STAGES = ["Germination", "Seedling", "Vegetative", "Flowering", "Fruiting", "Harvest"]
REGIONS       = ["North", "South", "East", "West", "Central"]
SEASONS       = ["Kharif", "Rabi", "Zaid", "Summer", "Winter"]
FERTILIZERS   = ["Urea", "DAP", "NPK", "Organic", "Compost", "None"]
WATER_Q       = ["Good", "Moderate", "Poor"]
AIR_Q         = ["Clean", "Moderate", "Polluted"]
STRESS_L      = ["None", "Mild", "Moderate", "High"]
SEVERITY_L    = ["None", "Low", "Moderate", "High", "Severe"]

YIELD_BENCHMARKS = {
    "Wheat"    : (2.5, 5.0),
    "Rice"     : (3.0, 6.0),
    "Maize"    : (3.0, 8.0),
    "Soybean"  : (1.5, 3.5),
    "Cotton"   : (1.0, 2.5),
    "Sugarcane": (40.0, 80.0),
    "Potato"   : (15.0, 35.0),
    "Tomato"   : (20.0, 50.0),
}


def show(df: pd.DataFrame, models: dict) -> None:
    st.title("📈 Yield Prediction")
    st.markdown(
        "Uses **Multiple Linear Regression** to estimate crop yield (t/ha) "
        "based on environmental, soil, and management inputs."
    )
    st.markdown("---")

    with st.form("yield_form"):
        st.subheader("🌾 Production Inputs & Resource Management")
        c1, c2 = st.columns(2)

        with c1:
            crop_type      = st.selectbox("Crop Type",        CROP_TYPES)
            nitrogen       = st.slider("Nitrogen (kg/ha)",   10.0, 150.0, 90.0)
            phosphorus     = st.slider("Phosphorus (kg/ha)",  5.0, 100.0, 50.0)
            potassium      = st.slider("Potassium (kg/ha)",  10.0, 200.0, 110.0)
            fertilizer     = st.selectbox("Fertilizer Used",  FERTILIZERS)

        with c2:
            irrigation_lvl = st.slider("Irrigation Level (%)", 0.0, 100.0, 65.0)
            sunlight_hours = st.slider("Sunlight Hours/day",  4.0,  14.0,  9.0)
            rainfall       = st.slider("Annual Rainfall (mm)", 200.0, 2000.0, 900.0)
            season         = st.selectbox("Season",        SEASONS)
            soil_type      = st.selectbox("Soil Type",        SOIL_TYPES)

        with st.expander("🛠️ Advanced Yield Modifiers (Defaults)"):
            c3, c4 = st.columns(2)
            with c3:
                growth_stage   = st.selectbox("Growth Stage",     GROWTH_STAGES, index=2)
                leaf_color     = st.selectbox("Leaf Color",       LEAF_COLORS, index=0)
            with c4:
                region         = st.selectbox("Region",        REGIONS, index=2)
                pest_presence  = st.selectbox("Pest Presence",    ["Yes","No"], index=1)

        submitted = st.form_submit_button("📊 Predict Yield", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Crop_Type"        : crop_type,
            "Soil_Type"        : soil_type,
            "Temperature"      : 26.0,    # Default
            "Humidity"         : 68.0,    # Default
            "Rainfall"         : rainfall,
            "pH_Level"         : 6.8,     # Default
            "Nitrogen"         : nitrogen,
            "Phosphorus"       : phosphorus,
            "Potassium"        : potassium,
            "Leaf_Color"       : leaf_color,
            "Leaf_Spots"       : 2,       # Default
            "Disease_Severity" : "None",  # Default
            "Irrigation_Level" : irrigation_lvl,
            "Sunlight_Hours"   : sunlight_hours,
            "Growth_Stage"     : growth_stage,
            "Pest_Presence"    : pest_presence,
            "Fertilizer_Used"  : fertilizer,
            "Region"           : region,
            "Season"           : season,
            "Water_Quality"    : "Good",  # Default
            "Air_Quality"      : "Clean", # Default
            "Soil_Moisture"    : 50.0,    # Default
            "NDVI_Index"       : 0.65,    # Default
            "Stress_Level"     : "None",  # Default
            "Leaf_Area"        : 40.0,    # Default
            "Chlorophyll_Level": 55.0,    # Default
        }])

        with st.spinner("Running Linear Regression model…"):
            predicted_yield = predict_yield(models, input_df)

        st.markdown("---")
        st.subheader("🎯 Yield Prediction Result")

        lo, hi = YIELD_BENCHMARKS.get(crop_type, (1.0, 50.0))

        col_r1, col_r2 = st.columns([1, 2])
        with col_r1:
            st.metric(
                label=f"🌾 Predicted {crop_type} Yield",
                value=f"{predicted_yield:.2f} t/ha",
                delta=f"vs avg {(lo+hi)/2:.1f} t/ha",
            )
            # Performance gauge
            norm = min(100, int((predicted_yield - lo) / max(hi - lo, 0.1) * 100))
            st.progress(max(0, norm))
            st.caption(f"National benchmark range: {lo}–{hi} t/ha")

        with col_r2:
            if predicted_yield >= hi * 0.8:
                st.success(
                    f"🏆 **Excellent yield!** {predicted_yield:.2f} t/ha is near the high end for {crop_type}.\n\n"
                    "Maintain current nutrient, irrigation, and crop protection practices."
                )
            elif predicted_yield >= lo:
                st.info(
                    f"✅ **Good yield.** {predicted_yield:.2f} t/ha is within the expected range.\n\n"
                    "Consider optimising nitrogen levels and irrigation scheduling to push higher."
                )
            else:
                st.warning(
                    f"⚠️ **Below-average yield.** {predicted_yield:.2f} t/ha is below the typical {lo} t/ha.\n\n"
                    "Review soil health, fertilizer application, and water availability."
                )
            st.markdown(
                f"**Key influencing factors:**\n"
                f"- Nitrogen: {nitrogen} kg/ha | Rainfall: {rainfall} mm\n"
                f"- Irrigation: {irrigation_lvl}% | Sunlight: {sunlight_hours} hrs/day\n"
                f"- Growth Stage: {growth_stage} | Season: {season}"
            )

        # Download
        out = input_df.copy()
        out["Predicted_Yield_t_ha"] = predicted_yield
        st.download_button(
            "⬇️ Download Yield Report (CSV)",
            data=out.to_csv(index=False).encode(),
            file_name="yield_prediction_report.csv",
            mime="text/csv",
        )
