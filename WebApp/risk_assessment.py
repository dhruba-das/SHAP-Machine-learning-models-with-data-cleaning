# risk_assessment.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utils import load_models, get_model_info
from shap_helpers import get_shap_explanation, create_shap_visualization, create_shap_waterfall
def get_feature_importance(model, feature_names, model_type):
    
    try:
        actual_model = model
        if isinstance(model, dict) and 'model' in model:
            actual_model = model['model']
        
        importances = None
        
        
        if hasattr(actual_model, 'feature_importances_'):
            importances = actual_model.feature_importances_
        elif hasattr(actual_model, 'coef_'):
            importances = np.abs(actual_model.coef_).flatten()
        
        if importances is not None and len(importances) == len(feature_names):
            
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            return None
            
    except Exception as e:
        st.error(f"Error getting feature importance for {model_type}: {e}")
        return None

def make_prediction(model_package, features_dict, model_type):
    
    st.info(f"🔍 Making prediction for '{model_type}' model")
    
    try:
        if model_package is None:
            return None, f"{model_type} model not available"
        
        
        actual_model = None
        feature_names = None
        scaler = None
        use_dataframe = False
        
        if isinstance(model_package, dict):
            
            
            
            for model_key in ['model', 'classifier', 'estimator']:
                if model_key in model_package:
                    actual_model = model_package[model_key]
                    
                    break
            
            
            if actual_model is None:
                for key, value in model_package.items():
                    if hasattr(value, 'predict') and hasattr(value, 'predict_proba'):
                        actual_model = value
                        st.write(f"✅ Found model-like object at key: '{key}'")
                        break
            
            
            for feature_key in ['features', 'feature_names', 'feature_names_in']:
                if feature_key in model_package:
                    feature_names = model_package[feature_key]
    
                    break
            
            
            scaler = model_package.get('scaler')
            
                
            
            
            use_dataframe = model_package.get('use_dataframe', False)
            
        else:
            
            actual_model = model_package
            if hasattr(actual_model, 'feature_names_in_'):
                feature_names = list(actual_model.feature_names_in_)
        
        
        if actual_model is None:
            return None, f"Could not find model object in {model_type} package"
        
        if not feature_names:
            return None, f"Could not find feature names for {model_type} model"
        
        
        
        
        
        
        input_df = pd.DataFrame([features_dict])
        
        
        input_df = input_df.reindex(columns=feature_names, fill_value=0)
        
        
        with st.expander(f"🔍 Debug: {model_type} Model Input"):
            st.write(f"Input shape: {input_df.shape}")
            st.write("First 10 features:")
            st.dataframe(input_df.iloc[:, :10])
            
            
            missing_features = [f for f in feature_names if f not in features_dict]
            if missing_features:
                
                st.write(":")
       
        
        if scaler is not None:
            try:
                input_scaled = scaler.transform(input_df)
                prediction_data = pd.DataFrame(input_scaled, columns=feature_names) if use_dataframe else input_scaled
                
                
                
                if np.isnan(input_scaled).any() or np.isinf(input_scaled).any():
                    st.error("⚠️ NaN or Inf detected after scaling!")
                    return None, "Invalid values after scaling"
                    
            except Exception as e:
                st.error(f"❌ Scaling failed: {e}")
                return None, f"Scaling error: {e}"
        else:
            prediction_data = input_df if use_dataframe else input_df.values
            st.write("ℹ️ No scaling applied")
        
        
        try:
            prediction = actual_model.predict(prediction_data)[0]
            prediction_proba = actual_model.predict_proba(prediction_data)[0]
            confidence = prediction_proba[1] if len(prediction_proba) > 1 else prediction_proba[0]
            
            st.write(f"✅ Prediction successful:")
            st.write(f"     - Prediction: {prediction} (0 = No Risk, 1 = Risk Present)")
            
            
            result = {
                'prediction': prediction,
                'confidence': confidence,
                'feature_names': feature_names,
                'missing_features': missing_features
            }
            
            return result, None
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            return None, f"Prediction error: {e}"
        
    except Exception as e:
        import traceback
        st.error(f"❌ Critical error in {model_type} prediction: {e}")
        st.code(traceback.format_exc())
        return None, str(e)
     

def process_patient_assessment(models, model_info, **kwargs):
    
    st.markdown("---")
    st.markdown("### 🔬 Risk Assessment Results")

    
    gender_encoded = 0 if kwargs['gender'] == 'Female' else 1
    ethnicity_map = {'Asian': 0, 'Black': 1, 'Other': 2, 'White': 3}
    ethnicity_encoded = ethnicity_map.get(kwargs['ethnicity'], 2)

    
    base_features = {
        'Age': kwargs['age'], 'Gender_Cleaned': gender_encoded, 'Ethnicity_Grouped': ethnicity_encoded,
        'Last HbA1c': kwargs['last_hba1c'], 'Last_eGFR_Numeric': kwargs['last_egfr'],
        'Hour_of_Day': kwargs['hour_of_day'], 'Day_of_Week': 5 if kwargs['is_weekend'] else 2,
        'Is_Weekend': int(kwargs['is_weekend']), 'Hours_Since_Admission': kwargs['hours_since_admission'],
        'Episode_Count': kwargs['episode_count'], 'Time_Since_Last_Episode': kwargs['time_since_last_episode'],
        'Ward_Risk_Level': kwargs['ward_risk_level'], 'Ward': 0, 'Ward sub category': 0, 
        'High_Risk_Specialty': 0, 'Length_of_Stay_Hours': kwargs['hours_since_admission'],
        'Missing_Labs_Count': 0,
    }
    patient_df = pd.DataFrame([base_features])

     
    
    patient_df['Age_Category'] = pd.cut(patient_df['Age'], bins=[0, 50, 65, 80, 120], labels=False, include_lowest=True, right=True)
    patient_df['Kidney_Function'] = pd.cut(patient_df['Last_eGFR_Numeric'], bins=[0, 30, 60, 90, 200], labels=False, include_lowest=True, right=True)
    patient_df['Stay_Duration_Category'] = pd.cut(patient_df['Hours_Since_Admission'], bins=[-1, 24, 72, 168, np.inf], labels=False, right=True)
    patient_df['Admission_Time_Category'] = pd.cut(patient_df['Hour_of_Day'], bins=[-1, 6, 12, 18, 23], labels=False, right=True)
    patient_df['Multiple_Episodes'] = (patient_df['Episode_Count'] > 1).astype(int)
    patient_df['Episode_Number'] = patient_df['Episode_Count'] + 1
    
    
    patient_df['Age_VeryElderly'] = (patient_df['Age'] >= 85).astype(int)
    patient_df['Age_Elderly'] = ((patient_df['Age'] >= 75) & (patient_df['Age'] < 85)).astype(int)
    patient_df['Age_HighRisk'] = ((patient_df['Age'] >= 70) & (patient_df['Age'] < 80)).astype(int)
    patient_df['Age_Squared'] = patient_df['Age'] ** 2
    patient_df['Age_Cubed'] = patient_df['Age'] ** 3
    patient_df['Age_Log'] = np.log1p(patient_df['Age'])
    patient_df['Age_Normalized'] = patient_df['Age'] / 100.0
    patient_df['Hour_Sin'] = np.sin(2 * np.pi * patient_df['Hour_of_Day'] / 24)
    patient_df['Hour_Cos'] = np.cos(2 * np.pi * patient_df['Hour_of_Day'] / 24)
    patient_df['Hour_Sin2'] = np.sin(4 * np.pi * patient_df['Hour_of_Day'] / 24)
    patient_df['Hour_Cos2'] = np.cos(4 * np.pi * patient_df['Hour_of_Day'] / 24)
    patient_df['EarlyMorning_2to6'] = ((patient_df['Hour_of_Day'] >= 2) & (patient_df['Hour_of_Day'] <= 6)).astype(int)
    patient_df['LateNight_22to2'] = ((patient_df['Hour_of_Day'] >= 22) | (patient_df['Hour_of_Day'] <= 2)).astype(int)
    patient_df['Afternoon_14to18'] = ((patient_df['Hour_of_Day'] >= 14) & (patient_df['Hour_of_Day'] <= 18)).astype(int)
    patient_df['Night_Overall'] = ((patient_df['Hour_of_Day'] >= 20) | (patient_df['Hour_of_Day'] <= 8)).astype(int)
    patient_df['HbA1c_Age_Risk'] = (patient_df['Last HbA1c'] / 10) * (patient_df['Age'] / 100)
    patient_df['Poor_Control_Elderly'] = ((patient_df['Last HbA1c'] > 8.0) & (patient_df['Age'] > 70)).astype(int)
    patient_df['Very_Poor_Control_VeryElderly'] = ((patient_df['Last HbA1c'] > 9.0) & (patient_df['Age'] > 80)).astype(int)
    patient_df['Excellent_Control'] = (patient_df['Last HbA1c'] < 7.0).astype(int)
    patient_df['Poor_Control'] = (patient_df['Last HbA1c'] > 8.5).astype(int)
    patient_df['Very_Poor_Control'] = (patient_df['Last HbA1c'] > 10.0).astype(int)  # ADDED MISSING FEATURE
    patient_df['eGFR_Age_Risk'] = (100 - patient_df['Last_eGFR_Numeric'].clip(0, 100)) * (patient_df['Age'] / 100)
    patient_df['Severe_CKD_Elderly'] = ((patient_df['Last_eGFR_Numeric'] < 30) & (patient_df['Age'] > 75)).astype(int)
    patient_df['Moderate_CKD_VeryElderly'] = ((patient_df['Last_eGFR_Numeric'] < 60) & (patient_df['Age'] > 80)).astype(int)
    patient_df['Normal_Kidney_Function'] = (patient_df['Last_eGFR_Numeric'] >= 90).astype(int)
    patient_df['Mild_CKD'] = ((patient_df['Last_eGFR_Numeric'] >= 60) & (patient_df['Last_eGFR_Numeric'] < 90)).astype(int)
    patient_df['Frequent_Episodes'] = (patient_df['Episode_Count'] >= 3).astype(int)
    patient_df['Very_Frequent_Episodes'] = (patient_df['Episode_Count'] >= 5).astype(int)
    patient_df['Extreme_Episodes'] = (patient_df['Episode_Count'] >= 8).astype(int)
    patient_df['Episode_Severity'] = np.minimum(patient_df['Episode_Count'] / 10, 1.0)
    patient_df['Episode_Log'] = np.log1p(patient_df['Episode_Count'])
    patient_df['High_Risk_Ward'] = (patient_df['Ward_Risk_Level'] >= 3).astype(int)
    patient_df['Very_High_Risk_Ward'] = (patient_df['Ward_Risk_Level'] >= 4).astype(int)
    patient_df['Low_Risk_Ward'] = (patient_df['Ward_Risk_Level'] <= 1).astype(int)
    patient_df['Night_VeryHighRisk_Ward'] = (((patient_df['Hour_of_Day'] >= 22) | (patient_df['Hour_of_Day'] <= 6)) & (patient_df['Ward_Risk_Level'] >= 4)).astype(int)
    
    basic_risk_score_components = []
    basic_risk_score_components.append(1 if patient_df['Age'].iloc[0] > 75 else 0)
    basic_risk_score_components.append(1 if patient_df['Last_eGFR_Numeric'].iloc[0] < 60 else 0)
    basic_risk_score_components.append(1 if patient_df['Last HbA1c'].iloc[0] > 8.0 else 0)
    basic_risk_score_components.append(1 if patient_df['Episode_Count'].iloc[0] >= 2 else 0)
    
    patient_df['Basic_Risk_Score'] = sum(basic_risk_score_components)
    patient_df['High_Basic_Risk'] = (patient_df['Basic_Risk_Score'] >= 3).astype(int)
    
   
    advanced_risk_score_components = []
    advanced_risk_score_components.append(2 if patient_df['Age'].iloc[0] > 80 else 0)
    advanced_risk_score_components.append(3 if patient_df['Last_eGFR_Numeric'].iloc[0] < 30 else 0)
    advanced_risk_score_components.append(2 if patient_df['Last HbA1c'].iloc[0] > 9.5 else 0)
    advanced_risk_score_components.append(2 if patient_df['Episode_Count'].iloc[0] >= 5 else 0)
    
    patient_df['Advanced_Risk_Score'] = sum(advanced_risk_score_components)
    patient_df['High_Advanced_Risk'] = (patient_df['Advanced_Risk_Score'] >= 5).astype(int)
    
   
    
    patient_df['Weekend_Night'] = (patient_df['Is_Weekend'] & ((patient_df['Hour_of_Day'] >= 20) | (patient_df['Hour_of_Day'] <= 8))).astype(int)
    patient_df['Weekend_EarlyMorning'] = (patient_df['Is_Weekend'] & ((patient_df['Hour_of_Day'] >= 2) & (patient_df['Hour_of_Day'] <= 6))).astype(int)
    patient_df['Elderly_with_CKD'] = ((patient_df['Age'] > 75) & (patient_df['Last_eGFR_Numeric'] < 60)).astype(int)
    patient_df['Night_High_Risk_Ward'] = (((patient_df['Hour_of_Day'] >= 22) | (patient_df['Hour_of_Day'] <= 6)) & (patient_df['Ward_Risk_Level'] >= 3)).astype(int)
    patient_df['Weekend_Emergency'] = (patient_df['Is_Weekend'] & (patient_df['Ward_Risk_Level'] >= 4)).astype(int)
    
    
    patient_df['Age_High_Recurrence_Risk'] = (patient_df['Age'] >= 75).astype(int)
    patient_df['Age_Very_High_Risk'] = (patient_df['Age'] >= 85).astype(int)
    patient_df['Age_Moderate_Risk'] = ((patient_df['Age'] >= 65) & (patient_df['Age'] < 75)).astype(int)
    patient_df['Severe_CKD'] = (patient_df['Last_eGFR_Numeric'] < 30).astype(int)
    patient_df['Moderate_CKD'] = ((patient_df['Last_eGFR_Numeric'] >= 30) & (patient_df['Last_eGFR_Numeric'] < 60)).astype(int)
    patient_df['Normal_Kidney'] = (patient_df['Last_eGFR_Numeric'] >= 90).astype(int)
    patient_df['Elderly_Poor_Control'] = ((patient_df['Age'] >= 75) & (patient_df['Last HbA1c'] > 8.0)).astype(int)
    patient_df['Elderly_CKD'] = ((patient_df['Age'] >= 75) & (patient_df['Last_eGFR_Numeric'] < 60)).astype(int)
    patient_df['Poor_Control_CKD'] = ((patient_df['Last HbA1c'] > 8.0) & (patient_df['Last_eGFR_Numeric'] < 60)).astype(int)
    patient_df['Triple_Risk'] = ((patient_df['Age'] >= 75) & (patient_df['Last HbA1c'] > 8.0) & (patient_df['Last_eGFR_Numeric'] < 60)).astype(int)
    patient_df['Night_Hours'] = ((patient_df['Hour_of_Day'] >= 22) | (patient_df['Hour_of_Day'] <= 6)).astype(int)
    patient_df['Early_Morning'] = ((patient_df['Hour_of_Day'] >= 2) & (patient_df['Hour_of_Day'] <= 6)).astype(int)
    patient_df['Meal_Times'] = (patient_df['Hour_of_Day'].isin([6,7,8,12,13,18,19])).astype(int)
    patient_df['High_Risk_Hours'] = ((patient_df['Hour_of_Day'] >= 1) & (patient_df['Hour_of_Day'] <= 5)).astype(int)
    patient_df['Weekend_Risk'] = patient_df['Is_Weekend'].copy()
    patient_df['Specialty_Risk'] = (patient_df['Ward_Risk_Level'] >= 4).astype(int)
    patient_df['Early_Admission'] = (patient_df['Hours_Since_Admission'] <= 24).astype(int)
    patient_df['Extended_Stay'] = (patient_df['Hours_Since_Admission'] >= 168).astype(int)
    patient_df['Medium_Stay'] = ((patient_df['Hours_Since_Admission'] > 48) & (patient_df['Hours_Since_Admission'] <= 120)).astype(int)
    patient_df['Many_Missing_Labs'] = (patient_df['Missing_Labs_Count'] >= 2).astype(int)
    patient_df['Some_Missing_Labs'] = (patient_df['Missing_Labs_Count'] == 1).astype(int)
    patient_df['Basic_Recurrence_Risk_Score'] = patient_df['Age_High_Recurrence_Risk'] + patient_df['Poor_Control'] + patient_df['Severe_CKD'] + patient_df['Night_Hours']
    patient_df['High_Basic_Risk'] = (patient_df['Basic_Recurrence_Risk_Score'] >= 3).astype(int)
    patient_df['Advanced_Risk_Score'] = (patient_df['Elderly_Poor_Control'] * 2) + (patient_df['Triple_Risk'] * 3) + patient_df['Night_High_Risk_Ward']
    patient_df['Very_High_Risk'] = (patient_df['Advanced_Risk_Score'] >= 4).astype(int)
    
    
    patient_df['Age_VeryElderly_Recurrent'] = (patient_df['Age'] >= 85).astype(int)
    patient_df['Age_Elderly_Recurrent'] = ((patient_df['Age'] >= 75) & (patient_df['Age'] < 85)).astype(int)
    patient_df['Recurrence_Risk_Hours'] = ((patient_df['Hour_of_Day'] >= 1) & (patient_df['Hour_of_Day'] <= 5)).astype(int)
    patient_df['Dawn_Phenomenon'] = ((patient_df['Hour_of_Day'] >= 4) & (patient_df['Hour_of_Day'] <= 8)).astype(int)
    patient_df['Night_Shift_Hours'] = ((patient_df['Hour_of_Day'] >= 23) | (patient_df['Hour_of_Day'] <= 7)).astype(int)
    patient_df['HbA1c_Age_Recurrence_Risk'] = (patient_df['Last HbA1c'] / 10) * (patient_df['Age'] / 100)
    patient_df['Elderly_Very_Poor_Control'] = ((patient_df['Last HbA1c'] > 9.0) & (patient_df['Age'] > 75)).astype(int)
    patient_df['Young_Poor_Control'] = ((patient_df['Last HbA1c'] > 8.0) & (patient_df['Age'] < 65)).astype(int)
    patient_df['Optimal_Control'] = (patient_df['Last HbA1c'] < 6.5).astype(int)
    patient_df['Dangerous_Control'] = (patient_df['Last HbA1c'] > 10.0).astype(int)
    patient_df['eGFR_Age_Recurrence_Risk'] = (100 - patient_df['Last_eGFR_Numeric'].clip(0, 100)) * (patient_df['Age'] / 100)
    patient_df['End_Stage_CKD'] = (patient_df['Last_eGFR_Numeric'] < 15).astype(int)
    patient_df['CKD_Recurrence_Risk'] = (patient_df['Last_eGFR_Numeric'] < 45).astype(int)
    patient_df['Normal_High_Kidney'] = (patient_df['Last_eGFR_Numeric'] >= 120).astype(int)
    patient_df['Very_Early_Admission'] = (patient_df['Hours_Since_Admission'] <= 6).astype(int)
    patient_df['Prolonged_Stay'] = (patient_df['Hours_Since_Admission'] >= 240).astype(int)
    patient_df['Critical_Period'] = ((patient_df['Hours_Since_Admission'] > 72) & (patient_df['Hours_Since_Admission'] <= 168)).astype(int)
    patient_df['Stay_Hours_Log'] = np.log1p(patient_df['Hours_Since_Admission'])
    patient_df['Maximum_Risk_Ward'] = (patient_df['Ward_Risk_Level'] >= 5).astype(int)
    patient_df['Moderate_Risk_Ward'] = ((patient_df['Ward_Risk_Level'] >= 2) & (patient_df['Ward_Risk_Level'] < 4)).astype(int)
    patient_df['Night_Maximum_Risk'] = (((patient_df['Hour_of_Day'] >= 22) | (patient_df['Hour_of_Day'] <= 6)) & (patient_df['Ward_Risk_Level'] >= 5)).astype(int)
    patient_df['Recurrence_Risk_Score'] = ((patient_df['Age'] > 75).astype(int) + (patient_df['Last_eGFR_Numeric'] < 45).astype(int) + (patient_df['Last HbA1c'] > 8.5).astype(int) + (patient_df['Hours_Since_Admission'] > 168).astype(int))
    patient_df['High_Recurrence_Risk'] = (patient_df['Recurrence_Risk_Score'] >= 3).astype(int)
    patient_df['Advanced_Recurrence_Score'] = ((patient_df['Age'] > 85).astype(int) * 3 + (patient_df['Last_eGFR_Numeric'] < 30).astype(int) * 2 + (patient_df['Last HbA1c'] > 9.5).astype(int) * 2 + (patient_df['Hours_Since_Admission'] > 240).astype(int))
    patient_df['Very_High_Recurrence_Risk'] = (patient_df['Advanced_Recurrence_Score'] >= 6).astype(int)
    patient_df['Weekend_High_Risk_Hours'] = (patient_df['Is_Weekend'] & ((patient_df['Hour_of_Day'] >= 1) & (patient_df['Hour_of_Day'] <= 5))).astype(int)
    patient_df['Weekday_Dawn'] = ((~patient_df['Is_Weekend'].astype(bool)) & ((patient_df['Hour_of_Day'] >= 4) & (patient_df['Hour_of_Day'] <= 8))).astype(int)
    patient_df['Poor_Monitoring_Poor_Control'] = ((patient_df['Missing_Labs_Count'] >= 2) & (patient_df['Last HbA1c'] > 8.5)).astype(int)

    features_dict = patient_df.to_dict(orient='records')[0]
    
    
    col1, col2 = st.columns(2)
    
    
    with col1:
        st.markdown("#### 🔴 Severe Hypoglycemia Risk")
        if models.get('severe'):
            result, error = make_prediction(models['severe'], features_dict, "severe")
            if result:
                risk_score = result['confidence']
                prediction = result['prediction']
                if risk_score >= 0.7: 
                    risk_level, risk_color, bg_color = "HIGH", "#D55E00", "#FFF2E6"
                elif risk_score >= 0.3: 
                    risk_level, risk_color, bg_color = "MODERATE", "#F0E442", "#FFFBCC"
                else: 
                    risk_level, risk_color, bg_color = "LOW", "#009E73", "#E6F7F1"
                
                st.markdown(f"""
                <div class="prediction-card" style="background: {bg_color}; border: 2px solid {risk_color};">
                    <h3 style="color: {risk_color}; margin: 0;">Risk Level: {risk_level}</h3>
                    <h2 style="color: {risk_color}; margin: 0.5rem 0;">{risk_score:.1%}</h2>
                    <p style="margin: 0; color: #374151;">Prediction: {'Severe Risk' if prediction == 1 else 'Low Risk'}</p>
                </div>
                """, unsafe_allow_html=True)
            else: 
                st.error(f"Prediction failed: {error}")
        else:
            st.error("❌ Severe hypoglycemia model not available")
            
    
    with col2:
        st.markdown("#### 🔄 Recurrent Hypoglycemia Risk")
        if models.get('recurrent'):
            result, error = make_prediction(models['recurrent'], features_dict, "recurrent")
            if result:
                risk_score = result['confidence']
                prediction = result['prediction']
                if risk_score >= 0.6: 
                    risk_level, risk_color, bg_color = "HIGH", "#dc2626", "#fee2e2"
                elif risk_score >= 0.3: 
                    risk_level, risk_color, bg_color = "MODERATE", "#d97706", "#fef3c7"
                else: 
                    risk_level, risk_color, bg_color = "LOW", "#059669", "#d1fae5"
                
                st.markdown(f"""
                <div class="prediction-card" style="background: {bg_color}; border: 2px solid {risk_color};">
                    <h3 style="color: {risk_color}; margin: 0;">Risk Level: {risk_level}</h3>
                    <h2 style="color: {risk_color}; margin: 0.5rem 0;">{risk_score:.1%}</h2>
                    <p style="margin: 0; color: #374151;">Prediction: {'Recurrent Risk' if prediction == 1 else 'Low Risk'}</p>
                </div>
                """, unsafe_allow_html=True)
            else: 
                st.error(f"Prediction failed: {error}")
        else:
            st.error("❌ Recurrent hypoglycemia model not available")
    
    st.markdown("---")
    st.markdown("### 🧠 AI Model Explanations (SHAP Analysis)")
    st.info("💡 **SHAP values show how each feature specifically contributes to THIS patient's risk score**")

    available_models = [(name, model) for name, model in models.items() if model]

    if not available_models:
        st.info("No models available for SHAP analysis.")
    else:
        for model_name, model_package in available_models:
            try:
                
                if isinstance(model_package, dict) and 'features' in model_package:
                    model_features = model_package['features']
                else:
                    st.warning(f"Could not load feature names for {model_name} model SHAP analysis")
                    continue
            
                st.markdown(f"#### 🔍 {model_name.title()} Model Explanation")
            
                with st.spinner(f"Generating SHAP explanations for {model_name} model..."):
                    
                    explanation, error = get_shap_explanation(
                        model_package, 
                        features_dict, 
                        model_features, 
                        model_name
                    )
            
                if explanation is not None:
                    
                    tab1, tab2, tab3 = st.tabs(["📊 Feature Impact", "🌊 Risk Breakdown", "📋 Details"])
                
                    with tab1:
                        st.markdown("**How each feature impacts this patient's risk:**")
                        fig, top_features = create_shap_visualization(explanation, model_name)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        
                            
                            st.markdown("**🔍 Interpretation:**")
                            st.markdown("- **Red bars**: Features increasing risk for this patient")
                            st.markdown("- **Blue bars**: Features decreasing risk for this patient")
                            st.markdown("- **Length**: How much each feature contributes")
                
                    with tab2:
                        st.markdown("**Step-by-step risk calculation:**")
                        waterfall_fig = create_shap_waterfall(explanation, model_name)
                        if waterfall_fig:
                            st.plotly_chart(waterfall_fig, use_container_width=True)
                        
                            
                            expected = explanation['expected_value']
                            final_risk = expected + explanation['shap_values'].sum()
                            st.markdown(f"""
                            **📊 Risk Summary:**
                            - **Population Average Risk**: {expected:.3f} ({expected:.1%})
                            - **This Patient's Risk**: {final_risk:.3f} ({final_risk:.1%})
                            - **Risk Change**: {final_risk - expected:+.3f} ({(final_risk - expected):.1%})
                            """)
                
                    with tab3:
                        st.markdown("**Detailed SHAP values:**")
                        if 'top_features' in locals():
                            
                            detailed_df = top_features.copy()
                            detailed_df['impact'] = detailed_df['shap_value'].apply(
                                lambda x: f"{'↑' if x > 0 else '↓'} {abs(x):.4f}"
                            )
                            detailed_df['direction'] = detailed_df['shap_value'].apply(
                                lambda x: "Increases Risk" if x > 0 else "Decreases Risk"
                            )
                        
                            display_df = detailed_df[['feature', 'feature_value', 'impact', 'direction']].copy()
                            display_df.columns = ['Feature', 'Patient Value', 'SHAP Impact', 'Effect']
                        
                            st.dataframe(display_df, use_container_width=True)
                        
                            
                            st.markdown("**🏥 Clinical Insights:**")
                            positive_features = detailed_df[detailed_df['shap_value'] > 0]
                            negative_features = detailed_df[detailed_df['shap_value'] < 0]
                        
                            if not positive_features.empty:
                                st.error("**⚠️ Risk-Increasing Factors:**")
                                for _, row in positive_features.head(3).iterrows():
                                    st.write(f"- **{row['feature']}**: {row['feature_value']:.2f} (Impact: +{row['shap_value']:.3f})")
                        
                            if not negative_features.empty:
                                st.success("**✅ Protective Factors:**")
                                for _, row in negative_features.head(3).iterrows():
                                    st.write(f"- **{row['feature']}**: {row['feature_value']:.2f} (Impact: {row['shap_value']:.3f})")
            
                else:
                    st.error(f"❌ SHAP analysis failed for {model_name}: {error}")
                    
                    st.info("Falling back to global feature importance...")
                    importance_df = get_feature_importance(model_package['model'] if isinstance(model_package, dict) else model_package, 
                                                     model_features, model_name)
                    if importance_df is not None:
                        st.markdown(f"#### {model_name.title()} Model - Top Risk Factors")
                        top_features = importance_df.head(10)
                    
                        fig = go.Figure(go.Bar(
                            x=top_features['importance'],
                            y=top_features['feature'],
                            orientation='h',
                            marker_color='steelblue'
                        ))
                        fig.update_layout(
                            title=f"Top 10 Risk Factors - {model_name.title()} Model",
                            xaxis_title="Importance",
                            yaxis_title="Feature",
                            yaxis={'categoryorder':'total ascending'},
                            height=400
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error in SHAP analysis for {model_name}: {e}")
                continue  

def create_individual_risk_assessment():    
    st.header("👤 Individual Patient Risk Assessment")
    st.markdown("*Enter patient characteristics for personalized hypoglycemia risk prediction.*")
    
    
    models = load_models()
    model_info = get_model_info(models)
    
    
    st.markdown("### 🤖 Model Status")
    col1, col2 = st.columns(2)
    
    with col1:
        if models.get('severe'):
            st.success("✅ **Severe Hypoglycemia Model**: Ready")
            if model_info.get('severe'):
                st.info(f"Features: {model_info['severe']['n_features']}, Type: {model_info['severe']['model_type']}")
        else:
            st.error("❌ **Severe Hypoglycemia Model**: Not Available")

    with col2:
        if models.get('recurrent'):
            st.success("✅ **Recurrent Hypoglycemia Model**: Ready")
            if model_info.get('recurrent'):
                st.info(f"Features: {model_info['recurrent']['n_features']}, Type: {model_info['recurrent']['model_type']}")
        else:
            st.error("❌ **Recurrent Hypoglycemia Model**: Not Available")

    if not models.get('severe') and not models.get('recurrent'):
        st.error("🚨 **No models available for prediction.** Please ensure model files are present.")
        return

    st.markdown("---")
    
    
    st.markdown("### 📋 Patient Information")
    
    
    with st.form("patient_assessment_form"):
        
        st.markdown("#### 👤 Demographics & Core Vitals")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=120, value=75, step=1, help="Patient's age in years.")
        with col2:
            
            gender = st.selectbox("Gender", ["Male", "Female"], index=1, help="Patient's gender.")
        with col3:
            
            ethnicity = st.selectbox("Ethnicity", ["White", "Black", "Asian", "Other"], index=0, help="Patient's ethnic group.")

        
        st.markdown("#### 🧪 Clinical Lab Values")
        col1, col2 = st.columns(2)
        with col1:
            
            last_hba1c = st.number_input("Last HbA1c (%)", min_value=4.0, max_value=18.0, value=8.5, step=0.1, help="Most recent HbA1c reading.")
        with col2:
            
            last_egfr = st.number_input("Last eGFR (ml/min/1.73m²)", min_value=5.0, max_value=150.0, value=45.0, step=1.0, help="Most recent eGFR value.")
            
        
        st.markdown("#### 🏥 Admission & Episode Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            
            hours_since_admission = st.number_input("Hours Since Admission", min_value=0, max_value=1000, value=72, step=1)
        with col2:
            
            episode_count = st.number_input("Previous Hypoglycemia Episodes", min_value=0, max_value=20, value=2, step=1, help="Number of previous hypo episodes during this admission.")
        with col3:
            
            time_since_last_episode = st.number_input("Hours Since Last Episode", min_value=0, max_value=500, value=24, step=1, help="Set to 0 if this is the first episode.")
            
        
        st.markdown("#### ⏰ Temporal & Location Context")
        col1, col2, col3 = st.columns(3)
        with col1:
            
            hour_of_day = st.slider("Hour of Day (24h)", 0, 23, 3)
        with col2:
            
            is_weekend = st.checkbox("Is it the weekend?", value=False)
        with col3:
             
            ward_risk_level = st.slider("Ward Risk Level", 1, 5, 3, help="A proxy for ward acuity (e.g., 1=General, 3=Medical, 5=ICU).")
            
        
        submit_button = st.form_submit_button("🔬 **Assess Patient Risk**", use_container_width=True)

    if submit_button:
        
        process_patient_assessment(
            models=models, 
            model_info=model_info, 
            age=age, 
            gender=gender, 
            ethnicity=ethnicity,
            last_hba1c=last_hba1c, 
            last_egfr=last_egfr, 
            hours_since_admission=hours_since_admission,
            episode_count=episode_count, 
            time_since_last_episode=time_since_last_episode,
            hour_of_day=hour_of_day, 
            is_weekend=is_weekend, 
            ward_risk_level=ward_risk_level
        )
