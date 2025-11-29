# utils.py
import streamlit as st
import pickle
import numpy as np

@st.cache_resource
def load_models():
    models = {}
    try:
        with open('hypoglycemia_model.pkl', 'rb') as f:
            models['severe'] = pickle.load(f)
        st.success("✅ Severe hypoglycemia model loaded.")
    except Exception as e:
        st.error(f"❌ Error loading severe model: {e}")
        models['severe'] = None
    try:
        with open('recurrent_hypoglycemia_model.pkl', 'rb') as f:
            models['recurrent'] = pickle.load(f)
        st.success("✅ Recurrent hypoglycemia model loaded.")
    except Exception as e:
        st.error(f"❌ Error loading recurrent model: {e}")
        models['recurrent'] = None
    return models

def get_model_info(models):
    info = {}
    
    for model_type, model_package in models.items():
        if model_package is not None:
            try:
                
                if isinstance(model_package, dict):
                    
                    if 'model' in model_package:
                        actual_model = model_package['model']
                        features = model_package.get('features', [])
                    elif 'classifier' in model_package:  
                        actual_model = model_package['classifier']
                        features = model_package.get('features', [])
                    else:
                        
                        actual_model = None
                        features = []
                        for key, value in model_package.items():
                            if hasattr(value, 'predict') and hasattr(value, 'predict_proba'):
                                actual_model = value
                                break
                        
                        
                        if 'features' in model_package:
                            features = model_package['features']
                        elif 'feature_names' in model_package:
                            features = model_package['feature_names']
                        elif hasattr(actual_model, 'feature_names_in_'):
                            features = list(actual_model.feature_names_in_)
                    
                    if actual_model is not None:
                        info[model_type] = {
                            'features': features,
                            'n_features': len(features) if features else 0,
                            'model_type': type(actual_model).__name__,
                            'package_keys': list(model_package.keys())
                        }
                    else:
                        info[model_type] = {
                            'features': [],
                            'n_features': 0,
                            'model_type': 'Unknown - no model found in package',
                            'package_keys': list(model_package.keys())
                        }
                
                else:
                    
                    if hasattr(model_package, 'feature_names_in_'):
                        features = list(model_package.feature_names_in_)
                    else:
                        features = []
                    
                    info[model_type] = {
                        'features': features,
                        'n_features': len(features),
                        'model_type': type(model_package).__name__
                    }
                        
            except Exception as e:
                info[model_type] = {
                    'features': [],
                    'n_features': 0,
                    'model_type': f"Error: {e}",
                    'error': str(e)
                }
        else:
            info[model_type] = None
    
    return info

def load_css():
    st.markdown("""
    <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 2px;
        }
    
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            padding-left: 20px;
            padding-right: 20px;
            background-color: #f0f2f6;
            border-radius: 4px;
            color: #262730;
            font-weight: 500;
        }
    
        .stTabs [aria-selected="true"] {
            background-color: #ff6b6b;
            color: white;
        }
    
        .risk-high { 
            background: #fee2e2; 
            border-left: 5px solid #dc2626; 
            padding: 1rem; 
            border-radius: 0.5rem; 
            margin: 1rem 0; 
            color: #7f1d1d !important;
        }
        .risk-moderate { 
            background: #fef3c7; 
            border-left: 5px solid #d97706; 
            padding: 1rem; 
            border-radius: 0.5rem; 
            margin: 1rem 0; 
            color: #92400e !important;
        }
        .risk-low { 
            background: #d1fae5; 
            border-left: 5px solid #059669; 
            padding: 1rem; 
            border-radius: 0.5rem; 
            margin: 1rem 0; 
            color: #065f46 !important;
        }
    
        .patient-input-card {
            background: white;
            padding: 1.5rem;
            border-radius: 0.75rem;
            border: 1px solid #e5e7eb;
            margin: 1rem 0;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        }
    
        .prediction-card {
            padding: 1.5rem;
            border-radius: 0.75rem;
            margin: 1rem 0;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
    
        .metric-card {
            background: #f8fafc;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #3b82f6;
            margin: 0.5rem 0;
        }
    </style>
    """, unsafe_allow_html=True)