import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import shap
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from fpdf import FPDF


model = load_model("fleet_health_model.h5")


feature_names = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp", "Engine Life" 
]


st.set_page_config(page_title="Fleet Health Dashboard", layout="wide")


st.markdown("""
    <style>
    .main { background-color: #f9f9f9; font-family: 'Arial', sans-serif; }
    .stButton > button { background-color: #007bff; color: white; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

st.title("🚗 AI-Powered Predictive Maintenance Dashboard")
st.write("Upload your fleet data to detect potential risks and receive maintenance recommendations.")


st.sidebar.header("Upload Fleet Data")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])


def identify_top_contributors(shap_values, features, top_n=1):
    abs_shap_values = np.abs(shap_values)  
    top_indices = np.argsort(abs_shap_values)[::-1][:top_n]  
    return [features[i] for i in top_indices]


def get_mitigation_recommendation(top_feature):
    recommendations = {
        "Engine rpm": "Check engine load and fuel efficiency. Inspect for excessive wear.",
        "Lub oil pressure": "Inspect lubrication system and ensure proper oil viscosity.",
        "Fuel pressure": "Check fuel injectors and fuel pump for blockages.",
        "Coolant pressure": "Examine the radiator and cooling system for leaks or clogging.",
        "Lub oil temp": "Monitor for overheating; change oil if necessary.",
        "Coolant temp": "Check thermostat and coolant levels for overheating risks.",
    }
    return recommendations.get(top_feature, "No specific action available.")

def predict_and_recommend(engine_input):
    engine_input = np.array(engine_input).reshape(1, -1)
    
    prediction = model.predict(engine_input)[0][0]
    status = "At Risk" if prediction < 0.5 else "Healthy"
    
  
    explainer = shap.Explainer(model, np.zeros((1, len(feature_names))))  
    shap_values = explainer(engine_input)
    
 
    top_contributor = identify_top_contributors(shap_values.values[0], feature_names)[0]
    recommendation = get_mitigation_recommendation(top_contributor)
    
    return status, top_contributor, recommendation, shap_values

def generate_pdf_report(data, filename="fleet_health_report.pdf"):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, "Fleet Health Report", ln=True, align="C")

    for index, row in data.iterrows():
        if row["Status"] == "At Risk":
            pdf.set_font("Arial", "B", 12)
            pdf.cell(200, 10, f"Engine {index+1}: At Risk", ln=True)
            
            pdf.set_font("Arial", "", 11)
            pdf.cell(200, 10, f"Primary Issue: {row['Top Contributor']}", ln=True)
            pdf.cell(200, 10, f"Recommended Action: {row['Recommendation']}", ln=True)
            pdf.ln(5)  

    pdf.output(filename)
    return filename

if uploaded_file:
    st.subheader("Uploaded Fleet Data")
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)


    if list(data.columns) != feature_names:
        st.error("Uploaded CSV format is incorrect. Ensure columns match expected features.")
    else:
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(data)

        results = []
        shap_values_list = []

        for i, row in enumerate(features_scaled):
            status, top_contributor, recommendation, shap_values = predict_and_recommend(row)
            results.append((status, top_contributor, recommendation))
            shap_values_list.append(shap_values)

    
        df_results = pd.DataFrame(results, columns=["Status", "Top Contributor", "Recommendation"])
        df_display = pd.concat([data, df_results], axis=1)

        st.subheader("Prediction Results")
        st.dataframe(df_display)

       
        st.subheader("Vehicle Health Overview")
        at_risk_count = (df_display['Status'] == 'At Risk').sum()
        healthy_count = (df_display['Status'] == 'Healthy').sum()
        
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie([healthy_count, at_risk_count], labels=['Healthy', 'At Risk'], 
               autopct='%1.1f%%', colors=['#28a745', '#dc3545'], startangle=90)
        ax.set_title("Fleet Health Distribution")
        st.pyplot(fig)

     
        health_summary = df_display['Status'].value_counts().reset_index()
        health_summary.columns = ['Condition', 'Count']
        fig_bar = px.bar(
            health_summary, x='Condition', y='Count', color='Condition',
            color_discrete_map={'Healthy': '#28a745', 'At Risk': '#dc3545'},
            title="Fleet Health Status", template='plotly_white'
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(title_x=0.5, xaxis_title="Condition", yaxis_title="Count")
        st.plotly_chart(fig_bar)

      
        at_risk_data = df_display[df_display['Status'] == 'At Risk']
        at_risk_avg = at_risk_data[feature_names].mean().reset_index()
        at_risk_avg.columns = ['Feature', 'Average Value']
        fig_risk = px.bar(at_risk_avg, x='Average Value', y='Feature', orientation='h',
                          title="Average Feature Metrics (At Risk Vehicles)",
                          color='Feature', template="plotly_white", text='Average Value')
        fig_risk.update_layout(title_x=0.5, xaxis_title="Average Value", yaxis_title="Feature")
        st.plotly_chart(fig_risk)

        
        fig_scatter = px.scatter(df_display, x='Engine rpm', y='Coolant temp', color='Status',
                                 title="Engine RPM vs Coolant Temperature",
                                 color_discrete_map={'Healthy': '#28a745', 'At Risk': '#dc3545'},
                                 template="plotly_white")
        fig_scatter.update_layout(title_x=0.5, xaxis_title="Engine RPM", yaxis_title="Coolant Temperature")
        st.plotly_chart(fig_scatter)


        if st.button("Download PDF Report"):
            pdf_file = generate_pdf_report(df_display)
            st.download_button(
                label="Download Report",
                data=open(pdf_file, "rb").read(),
                file_name="Fleet_Health_Report.pdf",
                mime="application/pdf"
            )
