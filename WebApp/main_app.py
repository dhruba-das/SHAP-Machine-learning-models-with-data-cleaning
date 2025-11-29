# main_app.py
import streamlit as st
import os
from utils import load_css
from data_processing import load_pattern_data_fixed
from dashboard_components import create_pattern_dashboard
from risk_assessment import create_individual_risk_assessment


st.set_page_config(
    page_title="GluCORRECT - Enhanced Analytics Platform",
    page_icon="🩺",
    layout="wide"
)


load_css()
def create_feature_dictionary():
    
    
    st.header("📚 Feature Dictionary")
    st.markdown("*Complete reference for all features used in hypoglycemia prediction models*")
    
    
    st.markdown("### 🔍 Search Features")
    search_term = st.text_input("Search for a feature name or keyword:", placeholder="e.g., 'age', 'night', 'kidney'")
    
    
    st.markdown("## 🎯 Target Variables")
    
    target_variables = [
        ("Severe_Hypoglycemia", "Binary indicator for severe hypoglycemia (glucose < 2.2 mmol/L)"),
        ("Hypoglycemia", "Binary indicator for general hypoglycemia (glucose < 4.0 mmol/L)"),
        ("Recurrent_Hypoglycemia", "Binary indicator for patients with multiple hypoglycemic episodes")
    ]
    
    create_feature_table(target_variables, search_term)
    
    
    st.markdown("## ⏰ Temporal Pattern Features")
    
    temporal_features = [
        ("Hour_of_Day", "Hour of glucose measurement (0-23)"),
        ("Day_of_Week", "Day of week (0=Monday, 6=Sunday)"),
        ("Month", "Month of glucose measurement"),
        ("Quarter", "Quarter of the year (1-4)"),
        ("Time_Category", "Categorized time periods (Night_Shift, Morning_Shift, Evening_Shift)"),
        ("Is_Weekend", "Binary indicator for weekend days (Saturday/Sunday)"),
        ("Hours_Since_Admission", "Number of hours elapsed since hospital admission"),
        ("Within_48h_Admission", "Binary indicator for measurements within 48 hours of admission"),
        ("Admission_Time_Category", "Categorized admission periods (First_6h, First_24h, First_48h, After_48h)"),
        ("Hour_Sin", "Sine transformation of hour (captures cyclical nature)"),
        ("Hour_Cos", "Cosine transformation of hour (captures cyclical nature)"),
        ("Hour_Sin2", "Double frequency sine transformation (2x cyclical pattern)"),
        ("Hour_Cos2", "Double frequency cosine transformation (2x cyclical pattern)")
    ]
    
    create_feature_table(temporal_features, search_term)
    
    
    st.markdown("## 🌙 High-Risk Time Features")
    
    high_risk_time_features = [
        ("Night_Hours", "Binary indicator for night hours (22:00-06:00)"),
        ("Early_Morning", "Binary indicator for early morning hours (02:00-06:00)"),
        ("EarlyMorning_2to6", "Binary indicator for high-risk early morning period (02:00-06:00)"),
        ("LateNight_22to2", "Binary indicator for late night period (22:00-02:00)"),
        ("Afternoon_14to18", "Binary indicator for afternoon period (14:00-18:00)"),
        ("Night_Overall", "Binary indicator for extended night period (20:00-08:00)"),
        ("Meal_Times", "Binary indicator for typical meal times (6-8am, 12-1pm, 6-7pm)"),
        ("High_Risk_Hours", "Binary indicator for highest risk hours (01:00-05:00)"),
        ("Recurrence_Risk_Hours", "Binary indicator for recurrence risk hours (01:00-05:00)"),
        ("Dawn_Phenomenon", "Binary indicator for dawn phenomenon period (04:00-08:00)"),
        ("Night_Shift_Hours", "Binary indicator for night shift period (23:00-07:00)")
    ]
    
    create_feature_table(high_risk_time_features, search_term)
    
    
    st.markdown("## 👥 Age-Related Features")
    
    age_features = [
        ("Age_Category", "Categorized age groups (Young_Adult, Middle_Age, Elderly, Very_Elderly)"),
        ("Age_High_Recurrence_Risk", "Binary indicator for high recurrence risk age (≥75 years)"),
        ("Age_Very_High_Risk", "Binary indicator for very high risk age (≥85 years)"),
        ("Age_Moderate_Risk", "Binary indicator for moderate risk age (65-74 years)"),
        ("Age_VeryElderly_Recurrent", "Binary indicator for very elderly recurrence risk (≥85 years)"),
        ("Age_Elderly_Recurrent", "Binary indicator for elderly recurrence risk (75-84 years)"),
        ("Age_VeryElderly", "Binary indicator for very elderly patients (≥85 years)"),
        ("Age_Elderly", "Binary indicator for elderly patients (75-84 years)"),
        ("Age_HighRisk", "Binary indicator for high-risk age group (70-79 years)"),
        ("Age_Squared", "Age squared (captures non-linear age effects)"),
        ("Age_Cubed", "Age cubed (captures complex age relationships)"),
        ("Age_Log", "Natural logarithm of age"),
        ("Age_Normalized", "Age divided by 100 (normalized scale)")
    ]
    
    create_feature_table(age_features, search_term)
    
    
    st.markdown("## 🧪 Clinical Laboratory Features")
    
    lab_features = [
        ("Kidney_Function", "Categorized kidney function (Severe_CKD, Moderate_CKD, Mild_CKD, Normal)"),
        ("Diabetes_Control", "Categorized diabetes control based on HbA1c (Very_Poor, Poor, Moderate, Good)"),
        ("Poor_Diabetes_Control", "Binary indicator for poor diabetes control (HbA1c > 8.0%)"),
        ("Very_Poor_Control", "Binary indicator for very poor control (HbA1c > 9.0%/10.0%)"),
        ("Excellent_Control", "Binary indicator for excellent control (HbA1c < 7.0%)"),
        ("Severe_CKD", "Binary indicator for severe chronic kidney disease (eGFR < 30)"),
        ("Moderate_CKD", "Binary indicator for moderate CKD (eGFR 30-59)"),
        ("Normal_Kidney", "Binary indicator for normal kidney function (eGFR ≥ 90)"),
        ("Mild_CKD", "Binary indicator for mild kidney disease (eGFR 60-89)"),
        ("Normal_Kidney_Function", "Binary indicator for normal kidney function (eGFR ≥ 90)"),
        ("End_Stage_CKD", "Binary indicator for end-stage kidney disease (eGFR < 15)"),
        ("CKD_Recurrence_Risk", "Binary indicator for CKD recurrence risk (eGFR < 45)"),
        ("Normal_High_Kidney", "Binary indicator for high normal kidney function (eGFR ≥ 120)"),
        ("HbA1c_Missing", "Binary indicator for missing HbA1c values")
    ]
    
    create_feature_table(lab_features, search_term)
    
    
    st.markdown("## 🏥 Hospital Stay Features")
    
    stay_features = [
        ("Stay_Duration_Category", "Categorized length of stay (Short_Stay, Medium_Stay, Long_Stay, Very_Long_Stay)"),
        ("Early_Admission", "Binary indicator for early admission period (≤24 hours)"),
        ("Extended_Stay", "Binary indicator for extended stay (≥168 hours/1 week)"),
        ("Medium_Stay", "Binary indicator for medium stay duration (48-120 hours)"),
        ("Very_Early_Admission", "Binary indicator for very early admission (≤6 hours)"),
        ("Prolonged_Stay", "Binary indicator for prolonged stay (≥240 hours/10 days)"),
        ("Critical_Period", "Binary indicator for critical period (72-168 hours/3-7 days)"),
        ("Stay_Hours_Log", "Natural logarithm of hours since admission")
    ]
    
    create_feature_table(stay_features, search_term)
    
    
    st.markdown("## 🏢 Ward and Location Features")
    
    ward_features = [
        ("High_Risk_Specialty", "Binary indicator for high-risk medical specialties"),
        ("Ward_Risk_Level", "Numerical risk level assigned to different wards"),
        ("Very_High_Risk_Ward", "Binary indicator for very high-risk wards (risk level ≥ 4/5)"),
        ("High_Risk_Ward", "Binary indicator for high-risk wards (risk level ≥ 3)"),
        ("Specialty_Risk", "Binary indicator for specialty-based risk"),
        ("Maximum_Risk_Ward", "Binary indicator for maximum risk wards (risk level ≥ 5)"),
        ("Moderate_Risk_Ward", "Binary indicator for moderate risk wards (risk level 2-3)"),
        ("Low_Risk_Ward", "Binary indicator for low risk wards (risk level ≤ 1)")
    ]
    
    create_feature_table(ward_features, search_term)
    
    
    st.markdown("## 📊 Glucose Measurement Features")
    
    glucose_features = [
        ("POCT_Method", "Binary indicator for Point-of-Care Testing glucose method"),
        ("Glucose_Category", "Categorized glucose levels (Severe_Hypo, Mild_Hypo, Normal, Elevated, High)"),
        ("Glucose_Severity_Score", "Numerical score based on glucose severity (1-5 scale)")
    ]
    
    create_feature_table(glucose_features, search_term)
    
    
    st.markdown("## 🔄 Episode and Recurrence Features")
    
    episode_features = [
        ("Episode_Count", "Total number of hypoglycemic episodes for the patient"),
        ("Multiple_Episodes", "Binary indicator for patients with multiple episodes"),
        ("Episode_Number", "Sequential episode number for each patient"),
        ("Time_Since_Last_Episode", "Hours since the previous hypoglycemic episode"),
        ("Frequent_Episodes", "Binary indicator for frequent episodes (≥3 episodes)"),
        ("Very_Frequent_Episodes", "Binary indicator for very frequent episodes (≥5 episodes)"),
        ("Extreme_Episodes", "Binary indicator for extreme episode frequency (≥8 episodes)"),
        ("Episode_Severity", "Normalized episode count (0-1 scale)"),
        ("Episode_Log", "Natural logarithm of episode count")
    ]
    
    create_feature_table(episode_features, search_term)
    
    
    st.markdown("## 📋 Data Quality Features")
    
    quality_features = [
        ("Missing_Labs_Count", "Count of missing laboratory values"),
        ("Many_Missing_Labs", "Binary indicator for many missing lab values (≥2)"),
        ("Some_Missing_Labs", "Binary indicator for some missing lab values (=1)")
    ]
    
    create_feature_table(quality_features, search_term)
    
    
    st.markdown("## 🔗 Interaction and Composite Features")
    
    interaction_features = [
        ("Elderly_with_CKD", "Binary indicator for elderly patients with chronic kidney disease"),
        ("Night_High_Risk_Ward", "Binary indicator for night hours in high-risk wards"),
        ("Weekend_Emergency", "Binary indicator for weekend emergency admissions (within 6 hours)"),
        ("HbA1c_Age_Risk", "Composite risk score combining HbA1c and age"),
        ("HbA1c_Age_Recurrence_Risk", "Recurrence-specific composite of HbA1c and age"),
        ("eGFR_Age_Risk", "Composite risk score combining kidney function and age"),
        ("eGFR_Age_Recurrence_Risk", "Recurrence-specific composite of kidney function and age"),
        ("Elderly_Poor_Control", "Binary indicator for elderly patients with poor diabetes control"),
        ("Elderly_Very_Poor_Control", "Binary indicator for elderly with very poor diabetes control"),
        ("Young_Poor_Control", "Binary indicator for young patients with poor control"),
        ("Poor_Control_Elderly", "Binary indicator for poor control in elderly patients"),
        ("Very_Poor_Control_VeryElderly", "Binary indicator for very poor control in very elderly"),
        ("Severe_CKD_Elderly", "Binary indicator for severe CKD in elderly patients"),
        ("Moderate_CKD_VeryElderly", "Binary indicator for moderate CKD in very elderly"),
        ("Elderly_CKD", "Binary indicator for elderly patients with any CKD"),
        ("Poor_Control_CKD", "Binary indicator for poor diabetes control with CKD"),
        ("Triple_Risk", "Binary indicator for triple risk (elderly + poor control + CKD)")
    ]
    
    create_feature_table(interaction_features, search_term)
    
    
    st.markdown("## 📈 Risk Scoring Features")
    
    risk_scoring_features = [
        ("Basic_Recurrence_Risk_Score", "Basic risk score for recurrence (sum of key risk factors)"),
        ("High_Basic_Risk", "Binary indicator for high basic risk (score ≥3)"),
        ("Advanced_Risk_Score", "Advanced weighted risk score"),
        ("Very_High_Risk", "Binary indicator for very high risk patients"),
        ("Basic_Risk_Score", "Basic risk score for severe hypoglycemia"),
        ("High_Advanced_Risk", "Binary indicator for high advanced risk (score ≥5)"),
        ("Recurrence_Risk_Score", "Specific risk score for recurrence prediction"),
        ("High_Recurrence_Risk", "Binary indicator for high recurrence risk (score ≥3)"),
        ("Advanced_Recurrence_Score", "Advanced recurrence risk score"),
        ("Very_High_Recurrence_Risk", "Binary indicator for very high recurrence risk (score ≥6)")
    ]
    
    create_feature_table(risk_scoring_features, search_term)
    
    
    st.markdown("## 🕐🏢 Time-Location Interaction Features")
    
    time_location_features = [
        ("Night_Maximum_Risk", "Binary indicator for night hours in maximum risk wards"),
        ("Night_VeryHighRisk_Ward", "Binary indicator for night hours in very high-risk wards"),
        ("Weekend_High_Risk_Hours", "Binary indicator for weekend high-risk hours"),
        ("Weekend_Night", "Binary indicator for weekend night periods"),
        ("Weekend_EarlyMorning", "Binary indicator for weekend early morning"),
        ("Weekday_Dawn", "Binary indicator for weekday dawn phenomenon"),
        ("Weekend_Risk", "Binary indicator for weekend-related risk")
    ]
    
    create_feature_table(time_location_features, search_term)
    
    
    st.markdown("## 🔀 Complex Interaction Features")
    
    complex_features = [
        ("Poor_Monitoring_Poor_Control", "Binary indicator for poor monitoring combined with poor control"),
        ("Optimal_Control", "Binary indicator for optimal diabetes control"),
        ("Dangerous_Control", "Binary indicator for dangerously poor control")
    ]
    
    create_feature_table(complex_features, search_term)
    
    
    st.markdown("## 📝 Notes")
    
    st.markdown("""
    - **Binary indicators:** Features with values 0 (No) or 1 (Yes)
    - **Categorical features:** Features with multiple discrete categories
    - **Numerical features:** Continuous or count-based features
    - **Composite features:** Features combining multiple risk factors
    - **Temporal features:** Features capturing time-based patterns and cyclical behaviors
    """)

def create_feature_table(features, search_term=""):
    
    
    
    if search_term:
        filtered_features = [
            (name, meaning) for name, meaning in features 
            if search_term.lower() in name.lower() or search_term.lower() in meaning.lower()
        ]
    else:
        filtered_features = features
    
    if filtered_features:
        
        import pandas as pd
        df = pd.DataFrame(filtered_features, columns=['Feature Name', 'Meaning'])
        
        
        st.dataframe(
            df, 
            use_container_width=True,
            hide_index=True,
            column_config={
                "Feature Name": st.column_config.TextColumn(
                    "Feature Name",
                    width="medium",
                ),
                "Meaning": st.column_config.TextColumn(
                    "Meaning",
                    width="large",
                )
            }
        )
    elif search_term:
        st.info(f"No features found matching '{search_term}'")

def main():
    
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h1 style="color: #2c3e50;">🩺 GluCORRECT</h1>
        <p style="font-size: 1.2rem;">Enhanced AI-Powered Hypoglycemia Risk Analysis Platform</p>
    </div>
    """, unsafe_allow_html=True)

   
    data_available = os.path.exists('cleaned_data_.csv')
    models_available = os.path.exists('hypoglycemia_model.pkl') and os.path.exists('recurrent_hypoglycemia_model.pkl')

    col1, col2, col3 = st.columns(3)
    with col1:
        if data_available:
            st.success("Pattern Data Available")
        else:
            st.error("Pattern Data Missing")
    with col2:
        if models_available:
            st.success("Models Available")
        else:
            st.warning("Models Missing")
    with col3:
        st.success(" Analysis Ready")

    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Pattern Dashboard", 
        "👤 Individual Analysis",
        "📋 Clinical Guidelines",
        "📚 Feature Dictionary"
    ])
    
    with tab1:
        if data_available:
            df = load_pattern_data_fixed()
            if df is not None:
                create_pattern_dashboard(df)
            else:
                st.error("There was an error processing the data file.")
        else:
            st.warning("Could not load data for the Pattern Analysis Dashboard because 'cleaned_data_.csv' is missing.")
    
    with tab2:
        if models_available:
            create_individual_risk_assessment()
        else:
            st.warning("Could not load the Individual Analysis tool because one or more model files (.pkl) are missing.")
        
    with tab3:
        st.header("📋 Clinical Guidelines & Recommendations")
        st.markdown("""
        ### 🎯 Hypoglycemia Risk Assessment Guidelines
        
        #### **Critical Risk Factors (Immediate Action Required):**
        - **🔴 Age ≥ 75 years** with additional comorbidities
        - **🔴 eGFR < 30 ml/min/1.73m²** (severe kidney disease)
        - **🔴 Multiple episodes** (≥3 in current admission)
        - **🔴 ICU/Critical care** admission status
        - **🔴 Poor diabetes control** (HbA1c ≥ 75 mmol/mol)
        
        #### **Moderate Risk Factors (Enhanced Monitoring):**
        - **🟡 Age 65-74 years**
        - **🟡 eGFR 30-59 ml/min/1.73m²** (moderate kidney disease)
        - **🟡 Recent admission** (within 48 hours)
        - **🟡 Weekend periods** (reduced staffing)
        
        #### **Emergency Response Protocol (Glucose < 4.0 mmol/L):**
        1. **🚨 Immediate Assessment**: Confirm glucose, assess consciousness.
        2. **⚡ Treatment (Conscious Patient)**: 15-20g fast-acting carbohydrate. Recheck in 15 mins.
        3. **🏥 Treatment (Unconscious Patient)**: Call emergency team. Administer IV glucose or IM glucagon.
        4. **📋 Follow-up Actions**: Recheck glucose until stable, provide long-acting carbohydrate, and review medication.
        """)
    with tab4: 
        create_feature_dictionary()
if __name__ == "__main__":
    main()