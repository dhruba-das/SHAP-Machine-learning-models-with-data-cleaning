# data_processing.py
import streamlit as st
import pandas as pd
import numpy as np

@st.cache_data
def load_pattern_data_fixed():
    
    try:
        
        possible_files = [
            'cleaned_data_.csv',
            'hypoglycemia_final_feature_updated.csv',
        ]
        
        df = None
        loaded_file = None
        for filename in possible_files:
            try:
                df = pd.read_csv(filename)
                loaded_file = filename
                st.success(f"✅ Loaded data from {filename}")
                break
            except FileNotFoundError:
                continue
        
        if df is None:
            st.error("No data file found. Please ensure one of the following files is available:")
            for f in possible_files:
                st.write(f"- {f}")
            return None
        
        
        
        
        
        
        if 'Glucose_Value' in df.columns:  
            try:
             
                df['Severe_Hypoglycemia'] = (df['Glucose_Value'] < 2.2).astype(int)
                
                glucose_filter = (df['Glucose_Value'] >= 2.2) & (df['Glucose_Value'] <= 4.0)
                df['Hypoglycemia'] = glucose_filter.astype(int)

                
                
        
                
                if 'UniqueID' in df.columns:
                    recurrence_counts = df['UniqueID'].value_counts()
                    df['Episode_Count'] = df['UniqueID'].map(recurrence_counts)
                    df['Recurrent_Hypoglycemia'] = (df['Episode_Count'] > 1).astype(int)
        
                
        
        
            except Exception as e:
                st.warning(f"⚠️ Could not create target variables: {e}")
        else:
            st.error("❌ Cannot create Hypoglycemia target variable - Glucose_Value column not found")
            st.write("**Available columns:**", list(df.columns))
            return None
        
        
        if 'Order_DateTime' in df.columns:
            try:
            
                df['Order_DateTime'] = pd.to_datetime(df['Order_DateTime'], errors='coerce')
                df['Hour_of_Day'] = df['Order_DateTime'].dt.hour
                df['Day_of_Week'] = df['Order_DateTime'].dt.dayofweek
                df['Day_Name'] = df['Order_DateTime'].dt.day_name()
                df['Is_Weekend'] = (df['Day_of_Week'] >= 5).astype(int)
                df['Month'] = df['Order_DateTime'].dt.month
                
            except Exception as e:
                st.warning(f" Could not process teðmporal features: {e}")
        elif 'TestDate' in df.columns and 'TestTime' in df.columns:
            
            try:
                df['DateTime'] = pd.to_datetime(df['TestDate'] + ' ' + df['TestTime'], errors='coerce')
                df['Hour_of_Day'] = df['DateTime'].dt.hour
                df['Day_of_Week'] = df['DateTime'].dt.dayofweek
                df['Day_Name'] = df['DateTime'].dt.day_name()
                df['Is_Weekend'] = (df['Day_of_Week'] >= 5).astype(int)
                df['Month'] = df['DateTime'].dt.month
                
            except Exception as e:
                st.warning(f" Could not process temporal features: {e}")
        
        



        
        
        if 'Age' in df.columns:
            try:
                
                df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
        
                
                valid_age_mask = df['Age'].notna() & (df['Age'] > 0)
        
                if valid_age_mask.sum() > 0:
                    df['Age_Category'] = np.nan
                    df.loc[valid_age_mask, 'Age_Category'] = pd.cut(
                        df.loc[valid_age_mask, 'Age'], 
                        bins=[0, 50, 65, 80, 120], 
                        labels=[0, 1, 2, 3]
                    ).astype(float)
            
                    df['Age_Group'] = 'Unknown'
                    df.loc[valid_age_mask, 'Age_Group'] = pd.cut(
                        df.loc[valid_age_mask, 'Age'], 
                        bins=[0, 50, 65, 80, 120], 
                        labels=['Young (18-49)', 'Middle (50-64)', 'Senior (65-79)', 'Elderly (80+)']
                    )
                    
                else:
                    st.warning("⚠️ No valid age data found")
            except Exception as e:
                st.warning(f"⚠️ Could not process age categories: {e}")
        
        
        
        if 'Last_eGFR_Numeric' in df.columns:
            try:
                
                df['Last_eGFR_Numeric'] = pd.to_numeric(df['Last_eGFR_Numeric'], errors='coerce')
        
                
                valid_egfr_mask = df['Last_eGFR_Numeric'].notna() & (df['Last_eGFR_Numeric'] > 0)
        
                if valid_egfr_mask.sum() > 0:
                    df['Kidney_Function'] = np.nan
                    df.loc[valid_egfr_mask, 'Kidney_Function'] = pd.cut(
                        df.loc[valid_egfr_mask, 'Last_eGFR_Numeric'], 
                        bins=[0, 30, 60, 90, 200], 
                        labels=[3, 2, 1, 0]
                    ).astype(float)
            
                    df['Kidney_Status'] = 'Unknown'
                    df.loc[valid_egfr_mask, 'Kidney_Status'] = pd.cut(
                        df.loc[valid_egfr_mask, 'Last_eGFR_Numeric'], 
                        bins=[0, 30, 60, 90, 200], 
                        labels=['Severe CKD (<30)', 'Moderate CKD (30-59)', 
                                'Mild CKD (60-89)', 'Normal (≥90)']
                    )
                    
                else:
                    st.warning("No valid eGFR data found")
            except Exception as e:
                st.warning(f"Could not process kidney function: {e}")
        
        
        if 'Last HbA1c' in df.columns:
            try:
                
                df['Last HbA1c'] = pd.to_numeric(df['Last HbA1c'], errors='coerce')
        
                
                valid_hba1c_mask = df['Last HbA1c'].notna() & (df['Last HbA1c'] > 0) & (df['Last HbA1c'] < 200)
        
                if valid_hba1c_mask.sum() > 0:
                    df['Diabetes_Control'] = np.nan
                    df.loc[valid_hba1c_mask, 'Diabetes_Control'] = pd.cut(
                        df.loc[valid_hba1c_mask, 'Last HbA1c'], 
                        bins=[0, 53, 75, 200], 
                        labels=[0, 1, 2]
                    ).astype(float)
            
                    df['HbA1c_Control'] = 'Unknown'
                    df.loc[valid_hba1c_mask, 'HbA1c_Control'] = pd.cut(
                        df.loc[valid_hba1c_mask, 'Last HbA1c'], 
                        bins=[0, 53, 75, 200], 
                        labels=['Well Controlled  (<53)', 'Moderately Controlled (53-74)', 'Less Controlled (≥75)']
                    )
                    
                else:
                    st.warning("No valid HbA1c data found")
            except Exception as e:
                st.warning(f"Could not process diabetes control: {e}")
        
        
        if 'Location' in df.columns:
            
            df['Location'] = df['Location'].astype(str).replace('nan', 'Unknown')
            df['Ward'] = df['Location']  
            
        elif 'Ward' in df.columns:
            
            df['Ward'] = df['Ward'].astype(str).replace('nan', 'Unknown')
            df['Location'] = df['Ward']  
            
        
        
        if 'Severe_Hypoglycemia' in df.columns:
            df['Risk_Category'] = df['Severe_Hypoglycemia'].apply(lambda x: 'Severe Hypoglycemia' if x == 1 else 'Normal')
        elif 'Hypoglycemia' in df.columns:
            df['Risk_Category'] = df['Hypoglycemia'].apply(lambda x: 'Hypoglycemia' if x == 1 else 'Normal')
        
        
        if 'Order_DateTime' in df.columns and 'Admission_DateTime' in df.columns:
            try:
                
                df['Order_DateTime'] = pd.to_datetime(df['Order_DateTime'], errors='coerce')
                df['Admission_DateTime'] = pd.to_datetime(df['Admission_DateTime'], errors='coerce')
        
                
                df['Hours_Since_Admission'] = (
                    df['Order_DateTime'] - df['Admission_DateTime']
                ).dt.total_seconds() / 3600
        
                
                valid_time_mask = df['Hours_Since_Admission'].notna()
        
                if valid_time_mask.sum() > 0:
                    df['Within_48h_Admission'] = 0
                    df.loc[valid_time_mask, 'Within_48h_Admission'] = (
                        df.loc[valid_time_mask, 'Hours_Since_Admission'] <= 48
                    ).astype(int)
                    st.info(f"✅ Created 48h admission indicator for {valid_time_mask.sum()} records")
                else:
                    st.warning("No valid admission time data found")
            except Exception as e:
                st.warning(f"Could not process admission timing: {e}")

        
        
        st.write(f"**Final processed columns:** {len(df.columns)}")
        
       
        key_columns = ['Age_Category', 'Kidney_Function', 'Diabetes_Control', 'Location', 'Hour_of_Day']
        available_key_cols = [col for col in key_columns if col in df.columns]
        
        if available_key_cols:
            
            for col in available_key_cols:
                dtype = df[col].dtype
                unique_values = df[col].nunique()
                sample_values = df[col].dropna().head(3).tolist()
                
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None