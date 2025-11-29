# shap_helpers.py
import streamlit as st
import pandas as pd
import numpy as np
import shap
import plotly.graph_objects as go
import traceback

def get_shap_explanation(model_package, patient_data, feature_names, model_type):
    
    try:
        
        model_or_pipeline, scaler = None, None
        if isinstance(model_package, dict):
            for model_key in ['model', 'classifier', 'estimator']:
                if model_key in model_package:
                    model_or_pipeline = model_package[model_key]
                    break
            scaler = model_package.get('scaler')
        else:
            model_or_pipeline = model_package

        if model_or_pipeline is None:
            return None, "Could not extract model/pipeline for SHAP analysis."

        model_to_explain = model_or_pipeline
        if hasattr(model_or_pipeline, 'steps'):
            model_to_explain = model_or_pipeline.steps[-1][1]

        
        input_df = pd.DataFrame([patient_data]).reindex(columns=feature_names, fill_value=0)
        final_input = input_df
        if scaler and not hasattr(model_or_pipeline, 'steps'):
            input_scaled = scaler.transform(input_df)
            final_input = pd.DataFrame(input_scaled, columns=feature_names)

        
        explainer = shap.TreeExplainer(model_to_explain)
        shap_values = explainer.shap_values(final_input)
        expected_value = explainer.expected_value

        

        
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]

        
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

        
        if isinstance(expected_value, (list, np.ndarray)) and len(expected_value) == 2:
            expected_value = expected_value[1]

        
        if isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
            shap_values = shap_values.flatten()
            
        if isinstance(expected_value, np.ndarray) and expected_value.size == 1:
            expected_value = float(expected_value.item())

        
        if len(shap_values) != len(feature_names):
            error_msg = f"Dimension mismatch: SHAP values length ({len(shap_values)}) doesn't match features ({len(feature_names)})."
            return None, error_msg

        explanation = {
            'shap_values': shap_values,
            'expected_value': expected_value,
            'feature_names': feature_names,
            'input_values': final_input.iloc[0].values,
            'model_type': type(model_to_explain).__name__
        }
        
        return explanation, None

    except Exception as e:
        import traceback
        st.error(f"An error occurred during SHAP analysis for {model_type}: {e}")
        st.code(traceback.format_exc())
        return None, str(e)

def create_shap_visualization(explanation, model_type, top_n=15):
   
    try:
        if explanation is None:
            return None, None
            
        
        shap_importance = pd.DataFrame({
            'feature': explanation['feature_names'],
            'shap_value': explanation['shap_values'],
            'abs_shap_value': np.abs(explanation['shap_values']),
            'feature_value': explanation['input_values']
        }).sort_values('abs_shap_value', ascending=False)
        
        top_features = shap_importance.head(top_n)
        
        
        fig = go.Figure()
        
        
        colors = ['#dc2626' if x > 0 else '#3b82f6' for x in top_features['shap_value']]
        
        fig.add_trace(go.Bar(
            y=top_features['feature'],
            x=top_features['shap_value'],
            orientation='h',
            marker_color=colors,
            text=[f"Value: {val:.2f}" for val in top_features['feature_value']],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>' +
                          'SHAP Value: %{x:.4f}<br>' +
                          'Feature Value: %{text}<br>' +
                          '<extra></extra>'
        ))
        
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        
        fig.update_layout(
            title=f"Top {top_n} Factors Influencing Patient Risk - {model_type.title()} Model",
            xaxis_title="SHAP Value (Contribution to Risk)",
            yaxis_title="Feature",
            height=max(400, len(top_features) * 35),
            yaxis={'categoryorder': 'total ascending'},
            margin=dict(l=150) 
        )
        
        return fig, top_features
        
    except Exception as e:
        import traceback
        st.error(f"Error creating SHAP visualization: {e}")
        st.code(traceback.format_exc())
        return None, None


def create_shap_waterfall(explanation, model_type):

    try:
        if explanation is None:
            return None
            
        shap_values = explanation['shap_values']
        feature_names = explanation['feature_names']
        input_values = explanation['input_values']
        expected_value = explanation['expected_value']
        
        
        shap_values = shap_values.flatten()
        input_values = input_values.flatten()
        

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_values,
            'abs_shap_value': np.abs(shap_values),
            'feature_value': input_values
        }).sort_values('abs_shap_value', ascending=False).head(10)
        
        
        features = ['Base Risk'] + list(feature_importance['feature']) + ['Final Risk']
        values = [expected_value] + list(feature_importance['shap_value']) + [0]
        cumulative = [expected_value]
        
        for val in feature_importance['shap_value']:
            cumulative.append(cumulative[-1] + val)
        
        final_risk = cumulative[-1]
        cumulative.append(final_risk)
        
        
        fig = go.Figure()
        
        
        fig.add_trace(go.Bar(
            x=[features[0]],
            y=[values[0]],
            name='Base Risk',
            marker_color='gray',
            text=[f"{values[0]:.3f}"],
            textposition='auto'
        ))
        
        
        for i, (feature, shap_val, cum_val) in enumerate(zip(feature_importance['feature'], 
                                                             feature_importance['shap_value'], 
                                                             cumulative[1:-1]), 1):
            color = '#D55E00' if shap_val > 0 else '#0173B2' 
            fig.add_trace(go.Bar(
                x=[feature],
                y=[shap_val],
                base=[cumulative[i-1]] if shap_val > 0 else [cum_val],
                name=f"{'Increases' if shap_val > 0 else 'Decreases'} Risk",
                marker_color=color,
                text=[f"{shap_val:+.3f}"],
                textposition='auto',
                showlegend=False if i > 1 else True
            ))
        
        
        fig.add_trace(go.Bar(
            x=[features[-1]],
            y=[final_risk],
            name='Final Risk',
            marker_color='orange',
            text=[f"{final_risk:.3f}"],
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"Risk Calculation Breakdown - {model_type.title()} Model",
            xaxis_title="Risk Factors",
            yaxis_title="Risk Score",
            height=500,
            xaxis={'tickangle': 45}
        )
        
        return fig
        
    except Exception as e:
        import traceback
        st.error(f"Error creating waterfall chart: {e}")
        st.code(traceback.format_exc())
        return None