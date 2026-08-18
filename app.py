import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Crop Recommendation Agent",
    page_icon="🌱",
    layout="wide"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load("best_crop_model.pkl")
    return model


model = load_model()


# ============================================================
# AGENT FUNCTION
# ============================================================

def crop_recommendation_agent(N, P, K, temperature,
                              humidity, ph, rainfall):

    # Create input DataFrame
    input_data = pd.DataFrame({
        "N": [N],
        "P": [P],
        "K": [K],
        "temperature": [temperature],
        "humidity": [humidity],
        "ph": [ph],
        "rainfall": [rainfall]
    })

    # Random Forest was trained without scaling,
    # so DO NOT apply crop_scaler.pkl here.

    prediction = model.predict(input_data)[0]

    # Prediction probabilities
    probabilities = model.predict_proba(input_data)[0]

    classes = model.classes_

    # Sort probabilities
    probability_df = pd.DataFrame({
        "Crop": classes,
        "Probability": probabilities
    })

    probability_df = probability_df.sort_values(
        by="Probability",
        ascending=False
    )

    return prediction, probability_df


# ============================================================
# HEADER
# ============================================================

st.title("🌱 Crop Recommendation Agent")

st.markdown(
    """
    ### Smart Agriculture Recommendation System

    Enter your soil and weather conditions below.
    The trained Machine Learning model will recommend
    the most suitable crop.
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🌾 About the Agent")

st.sidebar.info(
    """
    This Crop Recommendation Agent uses a
    trained Random Forest Machine Learning model.

    It considers:

    • Nitrogen (N)
    • Phosphorus (P)
    • Potassium (K)
    • Temperature
    • Humidity
    • Soil pH
    • Rainfall
    """
)

st.sidebar.success(
    "Best Model: Random Forest\n\n"
    "Accuracy: 99.55%"
)


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("🌍 Enter Soil & Weather Information")

col1, col2, col3 = st.columns(3)


with col1:

    N = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        max_value=200.0,
        value=90.0,
        step=1.0
    )

    P = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        max_value=200.0,
        value=42.0,
        step=1.0
    )

    K = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        max_value=250.0,
        value=43.0,
        step=1.0
    )


with col2:

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=-10.0,
        max_value=60.0,
        value=20.8,
        step=0.1
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=82.0,
        step=0.1
    )


with col3:

    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        step=0.1
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=202.9,
        step=0.1
    )


st.divider()


# ============================================================
# RECOMMEND BUTTON
# ============================================================

if st.button(
    "🌱 Recommend Crop",
    type="primary",
    use_container_width=True
):

    # Basic validation
    if N < 0 or P < 0 or K < 0:
        st.error("N, P and K values cannot be negative.")

    elif humidity < 0 or humidity > 100:
        st.error("Humidity must be between 0 and 100.")

    elif ph < 0 or ph > 14:
        st.error("pH must be between 0 and 14.")

    else:

        # Run agent
        prediction, probability_df = crop_recommendation_agent(
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        )

        # ====================================================
        # RESULT
        # ====================================================

        st.success("Analysis completed successfully!")

        st.subheader("🌾 Recommended Crop")

        st.markdown(
            f"""
            <div style="
                padding:25px;
                border-radius:15px;
                background-color:#e8f5e9;
                text-align:center;
                margin-bottom:20px;
            ">
                <h1>🌱 {prediction.upper()}</h1>
                <p style="font-size:18px;">
                    Recommended based on your soil and weather conditions
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        top_probability = probability_df.iloc[0]["Probability"]

        st.subheader("🎯 Model Confidence")

        st.progress(
            float(top_probability)
        )

        st.write(
            f"Confidence: **{top_probability * 100:.2f}%**"
        )


        # ====================================================
        # TOP RECOMMENDATIONS
        # ====================================================

        st.subheader("📊 Top Crop Recommendations")

        display_df = probability_df.head(5).copy()

        display_df["Probability"] = (
            display_df["Probability"] * 100
        ).round(2)

        display_df.rename(
            columns={
                "Probability": "Probability (%)"
            },
            inplace=True
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


        # ====================================================
        # INPUT SUMMARY
        # ====================================================

        st.subheader("📋 Input Summary")

        input_summary = pd.DataFrame({
            "Parameter": [
                "Nitrogen",
                "Phosphorus",
                "Potassium",
                "Temperature",
                "Humidity",
                "Soil pH",
                "Rainfall"
            ],

            "Value": [
                N,
                P,
                K,
                temperature,
                humidity,
                ph,
                rainfall
            ],

            "Unit": [
                "mg/kg",
                "mg/kg",
                "mg/kg",
                "°C",
                "%",
                "",
                "mm"
            ]
        })

        st.dataframe(
            input_summary,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🌱 Crop Recommendation Agent | "
    "Powered by Machine Learning & Streamlit"
)