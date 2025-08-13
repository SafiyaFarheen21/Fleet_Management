import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

model = load_model("fleet_maintenance_model.h5")

st.set_page_config(page_title="Fleet Maintenance Dashboard", layout="wide")

st.title("🚗 AI-Powered Predictive Maintenance Dashboard")
st.markdown("""
<style>
.main {
    background-color: #f9f9f9;
    font-family: 'Arial', sans-serif;
}
.stButton > button {
    background-color: #007bff;
    color: white;
    border-radius: 5px;
}
</style>
""", unsafe_allow_html=True)


st.sidebar.header("Upload Fleet Data")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])


if uploaded_file:
    st.subheader("Uploaded Fleet Data")
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)

    features = data[['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 
                     'Coolant pressure', 'lub oil temp', 'Coolant temp']]
    
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    predictions = model.predict(features_scaled)
    data['Predicted Condition'] = np.where(predictions > 0.5, 'Healthy', 'At Risk')

    st.subheader("Prediction Results")
    st.dataframe(data[['Engine rpm', 'Lub oil pressure', 'Fuel pressure',
                       'Coolant pressure', 'lub oil temp', 'Coolant temp', 
                       'Predicted Condition']])

    at_risk_count = (data['Predicted Condition'] == 'At Risk').sum()
    healthy_count = (data['Predicted Condition'] == 'Healthy').sum()

    st.subheader("Vehicle Health Overview")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie([healthy_count, at_risk_count], labels=['Healthy', 'At Risk'], 
           autopct='%1.1f%%', colors=['#28a745', '#dc3545'], startangle=90)
    ax.set_title("Fleet Health Distribution")
    st.pyplot(fig)

import plotly.express as px

health_summary = data['Predicted Condition'].value_counts().reset_index()
health_summary.columns = ['Condition', 'Count']

fig_bar = px.bar(
    health_summary,
    x='Condition',
    y='Count',
    color='Condition',
    color_discrete_map={
        'Healthy': '#28a745',  
        'At Risk': '#dc3545'  
    },
    title="Fleet Health Status",
    template='plotly_white'  
)


fig_bar.update_traces(textposition='outside')
fig_bar.update_layout(title_x=0.5, xaxis_title="Condition", yaxis_title="Count", 
                      template="plotly_white")
st.plotly_chart(fig_bar)

at_risk_data = data[data['Predicted Condition'] == 'At Risk']

at_risk_avg = at_risk_data[['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 
                            'Coolant pressure', 'lub oil temp', 'Coolant temp']].mean()

at_risk_avg = at_risk_avg.reset_index()
at_risk_avg.columns = ['Feature', 'Average Value']

fig_risk = px.bar(at_risk_avg, x='Average Value', y='Feature', orientation='h', 
                  title="Average Feature Metrics (At Risk Vehicles)",
                  color='Feature', template="plotly_white", text='Average Value')

fig_risk.update_layout(title_x=0.5, xaxis_title="Average Value", yaxis_title="Feature")
st.plotly_chart(fig_risk)


fig_scatter = px.scatter(data, x='Engine rpm', y='Coolant temp', color='Predicted Condition',
                         title="Engine RPM vs Coolant Temperature",
                         color_discrete_map={'Healthy': '#28a745', 'At Risk': '#dc3545'},
                         template="plotly_white")

fig_scatter.update_layout(title_x=0.5, xaxis_title="Engine RPM", yaxis_title="Coolant Temperature")
st.plotly_chart(fig_scatter)

from fpdf import FPDF

def generate_pdf(data):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.set_text_color(0, 0, 0)

    pdf.set_font("Arial", style="B", size=16)
    pdf.cell(200, 10, txt="Fleet Maintenance Report", ln=True, align='C')
    pdf.ln(10)


    pdf.set_font("Arial", size=12)
    healthy_count = (data['Predicted Condition'] == 'Healthy').sum()
    at_risk_count = (data['Predicted Condition'] == 'At Risk').sum()
    pdf.cell(200, 10, txt=f"Total Vehicles: {len(data)}", ln=True)
    pdf.cell(200, 10, txt=f"Healthy Vehicles: {healthy_count}", ln=True)
    pdf.cell(200, 10, txt=f"At-Risk Vehicles: {at_risk_count}", ln=True)
    pdf.ln(10)

    pdf.set_font("Arial", style="B", size=12)
    pdf.cell(40, 10, "Engine rpm", border=1)
    pdf.cell(40, 10, "Lub Oil Pressure", border=1)
    pdf.cell(40, 10, "Coolant Temp", border=1)
    pdf.cell(40, 10, "Condition", border=1)
    pdf.ln()

    pdf.set_font("Arial", size=10)
    for index, row in data.iterrows():
        pdf.cell(40, 10, f"{row['Engine rpm']:.2f}", border=1)
        pdf.cell(40, 10, f"{row['Lub oil pressure']:.2f}", border=1)
        pdf.cell(40, 10, f"{row['Coolant temp']:.2f}", border=1)

        if row['Predicted Condition'] == "At Risk":
            pdf.set_text_color(255, 0, 0)  # Red
        pdf.cell(40, 10, row['Predicted Condition'], border=1)
        pdf.set_text_color(0, 0, 0)  # Reset to black
        pdf.ln()

    pdf_path = "fleet_report.pdf"
    pdf.output(pdf_path)
    return pdf_path

if st.button("Download Report"):
    pdf_file = generate_pdf(data)
    with open(pdf_file, "rb") as f:
        st.download_button("Download Fleet Report", f, file_name="fleet_report.pdf")
