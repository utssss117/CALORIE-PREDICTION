import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# -------------------
# Load model
# -------------------
model = joblib.load("calorie_model.pkl")

st.set_page_config(page_title="Calorie Prediction Dashboard", layout="wide")
st.title("🔥 AI-Powered Calorie Prediction Dashboard")

# -------------------
# Sidebar Inputs
# -------------------
st.sidebar.header("Enter Your Details")
age = st.sidebar.slider("Age", 18, 60, 25)
weight = st.sidebar.slider("Weight (kg)", 40, 120, 70)
height = st.sidebar.slider("Height (cm)", 140, 200, 170)
duration = st.sidebar.slider("Workout Duration (min)", 5, 120, 30)
heart_rate = st.sidebar.slider("Heart Rate (bpm)", 60, 180, 100)
body_temp = st.sidebar.slider("Body Temperature (°C)", 35, 40, 37)

# -------------------
# Predict for single input
# -------------------
if st.sidebar.button("Predict"):
    df = pd.DataFrame([[age, weight, height, duration, heart_rate, body_temp]],
                      columns=["Age", "Weight", "Height", "Duration", "Heart_Rate", "Body_Temp"])
    pred = model.predict(df)[0]

    # Show result as metric
    st.metric("🔥 Estimated Calories Burned", f"{pred:.2f} kcal")

    # ✅ Fixed: Bar chart of inputs
    df_melted = df.melt(var_name="Feature", value_name="Value")
    fig_bar = px.bar(df_melted, x="Feature", y="Value", text="Value",
                     title="Your Input Features")
    st.plotly_chart(fig_bar, use_container_width=True)

    # Line chart for calories vs duration simulation
    sim_data = []
    for d in range(5, 65, 5):
        temp_df = pd.DataFrame([[age, weight, height, d, heart_rate, body_temp]],
                               columns=["Age", "Weight", "Height", "Duration", "Heart_Rate", "Body_Temp"])
        sim_pred = model.predict(temp_df)[0]
        sim_data.append([d, sim_pred])
    sim_df = pd.DataFrame(sim_data, columns=["Duration", "Calories"])

    fig_line = px.line(sim_df, x="Duration", y="Calories", markers=True,
                       title="Calories Burned vs Duration")
    st.plotly_chart(fig_line, use_container_width=True)

# -------------------
# Batch Prediction from CSV
# -------------------
st.subheader("📂 Upload CSV for Batch Prediction")
uploaded = st.file_uploader(
    "Upload CSV file with columns: Age,Weight,Height,Duration,Heart_Rate,Body_Temp",
    type="csv"
)

if uploaded:
    batch_df = pd.read_csv(uploaded)

    # ✅ Keep only expected columns (to avoid mismatch error)
    expected_cols = ["Age", "Weight", "Height", "Duration", "Heart_Rate", "Body_Temp"]
    batch_df = batch_df[expected_cols]

    # Predictions
    preds = model.predict(batch_df)
    batch_df["Predicted_Calories"] = preds

    st.dataframe(batch_df.head(20))

    # Scatter plot for batch predictions
    fig_scatter = px.scatter(batch_df, x="Duration", y="Predicted_Calories",
                             color="Weight", size="Heart_Rate",
                             title="Batch Predictions Visualization")
    st.plotly_chart(fig_scatter, use_container_width=True)
