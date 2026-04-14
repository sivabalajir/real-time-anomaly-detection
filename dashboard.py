import streamlit as st
import pandas as pd
import requests
import time

st.title("Real-Time System Monitoring Dashboard")

# API URL
API_URL = "http://127.0.0.1:8000/predict"

# Load data
df = pd.read_csv("processed_metrics.csv")

# Display charts
st.line_chart(df[["cpu_percent", "memory_percent"]])

# Call API
response = requests.get(API_URL)
result = response.json()

st.write("### Anomaly Detection Result")
st.json(result)

# Alert
if result["anomaly_count"] > 0:
    st.error("🚨 Anomaly Detected!")
else:
    st.success("✅ System Normal")