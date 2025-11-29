# dashboard_components.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

def create_dashboard_metrics(df):
    
    
    total_records = len(df)
    total_patients = df['CodePatientID 1_588'].nunique() if 'CodePatientID 1_588' in df.columns else total_records
    hypoglycemia_cases = df['Hypoglycemia'].sum()
    hypoglycemia_rate = df['Hypoglycemia'].mean()
    
    
    high_risk_locations = 0
    if 'Location' in df.columns:
        location_stats = df.groupby('Location')['Hypoglycemia'].agg(['count', 'mean']).reset_index()
        location_stats = location_stats[location_stats['count'] >= 3]
        high_risk_locations = len(location_stats[location_stats['mean'] > hypoglycemia_rate])
    
    
    peak_hour_rate = "N/A"
    peak_risk = 0
    peak_hour_volume = "N/A"
    peak_volume = 0

    if 'Hour_of_Day' in df.columns:
        
        hourly_risk = df.groupby('Hour_of_Day')['Hypoglycemia'].mean()
        peak_hour_rate = hourly_risk.idxmax()
        peak_risk = hourly_risk.max()
    
        
        hypoglycemia_only = df[df['Hypoglycemia'] == 1]  
        if not hypoglycemia_only.empty:
            hourly_hypo_cases = hypoglycemia_only.groupby('Hour_of_Day').size()
            peak_hour_volume = hourly_hypo_cases.idxmax()
            peak_volume = hourly_hypo_cases.max()
        else:
            peak_hour_volume = "N/A"
            peak_volume = 0
    
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Records", f"{total_records:,}")

    with col2:
        st.metric("Hypoglycemia Rate", f"{hypoglycemia_rate:.2%}", 
                delta=f"{hypoglycemia_cases} cases")

    with col3:
        st.metric("Peak Risk Hour (Rate)", 
                f"{peak_hour_rate}:00" if peak_hour_rate != "N/A" else "N/A",
                    delta=f"{peak_risk:.1%} rate" if peak_hour_rate != "N/A" else None)

    with col4:
        st.metric("Peak Volume Hour (Cases)", 
                f"{peak_hour_volume}:00" if peak_hour_volume != "N/A" else "N/A",
                delta=f"{peak_volume} cases" if peak_hour_volume != "N/A" else None)

    with col5:
        
        weekend_risk = "N/A"
        if 'Is_Weekend' in df.columns:
            weekend_rate = df[df['Is_Weekend'] == 1]['Hypoglycemia'].mean()
            weekday_rate = df[df['Is_Weekend'] == 0]['Hypoglycemia'].mean()
            if weekday_rate > 0:
                weekend_diff = ((weekend_rate - weekday_rate) / weekday_rate * 100)
                weekend_risk = f"{weekend_rate:.2%}"
                delta_text = f"{weekend_diff:+.1f}% vs weekday"
            else:
                delta_text = None
        else:
            delta_text = None
    
        st.metric("Weekend Risk", weekend_risk, delta=delta_text)

def create_temporal_analysis(df):
    
    
    st.markdown("### 🕐 Temporal Risk Patterns")
    
    
    time_col = None
    if 'Hour_of_Day' in df.columns:
        time_col = 'Hour_of_Day'
    elif 'Hour' in df.columns:
        time_col = 'Hour'
    
    if time_col is None:
        st.warning("⚠️ Temporal analysis not available - missing time data")
        return
    
    
    hypoglycemia_cases = df[df['Hypoglycemia'] == 1] 
    
    if len(hypoglycemia_cases) == 0:
        st.warning("⚠️ No hypoglycemia cases found for temporal analysis")
        return
    
    
    hourly_hypo_counts = hypoglycemia_cases[time_col].value_counts().sort_index()
    
    
    hourly_total_counts = df[time_col].value_counts().sort_index()
    
    
    hours = sorted(set(hourly_hypo_counts.index) | set(hourly_total_counts.index))
    hourly_stats = pd.DataFrame({
        time_col: hours,
        'hypo_cases': [hourly_hypo_counts.get(h, 0) for h in hours],
        'total_records': [hourly_total_counts.get(h, 0) for h in hours]
    })
    
    
    hourly_stats['hypo_rate'] = hourly_stats.apply(
        lambda row: (row['hypo_cases'] / row['total_records'] * 100) if row['total_records'] > 0 else 0, 
        axis=1
    )
    
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    
    fig.add_trace(
        go.Scatter(
            x=hourly_stats[time_col],
            y=hourly_stats['hypo_rate'],
            mode='lines+markers',
            name='Hypoglycemia Rate (%)',
            line=dict(color='#D55E00', width=3),  # Orange-red
            marker=dict(size=8)
        ),
        secondary_y=False,
    )
    
    
    fig.add_trace(
        go.Bar(
            x=hourly_stats[time_col],
            y=hourly_stats['hypo_cases'],
            name='Hypoglycemia Cases',
            opacity=0.6,
            marker_color='#56B4E9'  # Blue
        ),
        secondary_y=True,
    )
    

    fig.update_xaxes(title_text="Hour of Day")
    fig.update_yaxes(title_text="Hypoglycemia Rate (%)", secondary_y=False)
    fig.update_yaxes(title_text="Hypoglycemia Cases", secondary_y=True)
    fig.update_layout(title="Hourly Hypoglycemia Patterns", height=500)
    
    st.plotly_chart(fig, use_container_width=True)
    
    
    peak_hour = hourly_stats.loc[hourly_stats['hypo_cases'].idxmax(), time_col]
    peak_cases = hourly_stats['hypo_cases'].max()
    peak_rate_hour = hourly_stats.loc[hourly_stats['hypo_rate'].idxmax(), time_col]
    peak_rate = hourly_stats['hypo_rate'].max()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Peak Volume Hour", f"{peak_hour}:00", f"{peak_cases} cases")
    with col2:
        st.metric("Peak Rate Hour", f"{peak_rate_hour}:00", f"{peak_rate:.1f}%")
    st.markdown("Hypoglycemia Rate (%) = (Hypoglycemia Cases at Hour X / Total Records (Blood glucose measurements) at Hour X) × 100")
    st.markdown("Peak Volume Hour is the hour of the day when the highest absolute number of hypoglycemia cases occur, regardless of how many total tests were performed during that hour.")
    
    if 'Day_Name' in df.columns:
        st.markdown("#### Day of Week Patterns")
        
        dow_stats = hypoglycemia_cases.groupby('Day_Name').size().reset_index(name='cases')
        
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_stats['Day_Name'] = pd.Categorical(dow_stats['Day_Name'], categories=day_order, ordered=True)
        dow_stats = dow_stats.sort_values('Day_Name').dropna()
        
        if not dow_stats.empty:
            
            fig = go.Figure()
            colorblind_palette = ['#0173B2', '#DE8F05', '#029E73', '#CC78BC', '#CA9161', '#FBAFE4', '#949494']

            fig.add_trace(go.Bar(
                x=dow_stats['Day_Name'],
                y=dow_stats['cases'],
                name='Hypoglycemia Cases',
                marker_color=colorblind_palette[:len(dow_stats)],
                text=[f"{cases} cases" for cases in dow_stats['cases']],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Day of Week Hypoglycemia Cases",
                xaxis_title="Day of Week",
                yaxis_title="Hypoglycemia Cases",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

def create_location_analysis(df):
    
    
    st.markdown("### 📍 Location-Based Risk Analysis")
    
    if 'Location' not in df.columns:
        st.error("❌ Location column not found in dataset")
        st.write("**Available columns:**", list(df.columns))
        return
    
    
    location_stats = df.groupby('Location')['Hypoglycemia'].agg(['count', 'sum', 'mean']).reset_index()
    location_stats = location_stats[location_stats['count'] >= 3]  
    
    if location_stats.empty:
        st.warning("⚠️ No locations with sufficient data (minimum 3 cases)")
        return
    
    location_stats['Risk_Ratio'] = location_stats['mean'] / df['Hypoglycemia'].mean()
    location_stats = location_stats.sort_values('mean', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Location Risk Rankings")
        def get_colorblind_risk_color(risk_ratio):
            if risk_ratio > 1.2:
                return '#D55E00'  
            elif risk_ratio > 1.0:
                return '#F0E442' 
            else:
                return '#009E73'  
        
        fig = go.Figure(go.Bar(
            y=location_stats['Location'].astype(str),
            x=location_stats['mean'] * 100,
            orientation='h',
            marker_color=[get_colorblind_risk_color(risk) for risk in location_stats['Risk_Ratio']],
            text=[f"{rate:.1%} ({cases}/{total})" 
                    for rate, cases, total in zip(location_stats['mean'], location_stats['sum'], location_stats['count'])],
            textposition='auto'
        ))
        
        
        fig.add_vline(
            x=df['Hypoglycemia'].mean() * 100, 
            line_dash="dash", 
            line_color="gray",
            annotation_text="Hospital Average"
        )
        
        fig.update_layout(
            title="Location Hypoglycemia Rates",
            xaxis_title="Hypoglycemia Rate (%)",
            yaxis_title="Location",
            height=max(400, len(location_stats) * 25)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Location Risk vs Volume")
        
        
        fig = go.Figure()
        
        
        if len(location_stats) > 0:
            min_size = 10
            max_size = 100
            
            
            raw_sizes = np.sqrt(location_stats['sum'])
            if raw_sizes.max() > raw_sizes.min():
                
                size_range = max_size - min_size
                normalized_sizes = ((raw_sizes - raw_sizes.min()) / (raw_sizes.max() - raw_sizes.min())) * size_range + min_size
            else:
                normalized_sizes = np.full(len(raw_sizes), (min_size + max_size) / 2)
            
            
            fig.add_trace(go.Scatter(
                x=location_stats['count'],
                y=location_stats['mean'] * 100,
                mode='markers',
                marker=dict(
                    size=normalized_sizes,
                    color=location_stats['Risk_Ratio'],
                    colorscale=[[0, '#009E73'], [0.5, '#F0E442'], [1, '#D55E00']],  # Green -> Yellow -> Orange-red
                    showscale=True,
                    colorbar=dict(title="Risk Ratio"),
                    sizemode='diameter',
                    line=dict(width=1, color='black'),
                    opacity=0.7
                ),
                text=[f"<b>{loc}</b><br>Rate: {rate:.1%}<br>Cases: {cases}/{total}<br>Risk Ratio: {ratio:.2f}" 
                      for loc, rate, cases, total, ratio in zip(
                          location_stats['Location'], 
                          location_stats['mean'], 
                          location_stats['sum'], 
                          location_stats['count'],
                          location_stats['Risk_Ratio']
                      )],
                hovertemplate='%{text}<extra></extra>',
                name='Locations'
            ))
            
            
            fig.add_hline(
                y=df['Hypoglycemia'].mean() * 100, 
                line_dash="dash", 
                line_color="gray",
                annotation_text="Hospital Average"
            )
            
            fig.update_layout(
                title="Location Risk vs Patient Volume",
                xaxis_title="Total Patients",
                yaxis_title="Hypoglycemia Rate (%)",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data available for bubble chart")
    
    
    st.markdown("#### Location Statistics Summary")
    
    
    display_stats = location_stats.copy()
    display_stats['Hypoglycemia_Rate'] = display_stats['mean'].apply(lambda x: f"{x:.1%}")
    display_stats['Cases_Total'] = display_stats.apply(lambda x: f"{x['sum']}/{x['count']}", axis=1)
    display_stats['Risk_Level'] = display_stats['Risk_Ratio'].apply(
        lambda x: "🔴 High" if x > 1.5 else "🟡 Elevated" if x > 1.2 else "🟢 Normal"
    )
    
    summary_table = display_stats[['Location', 'Cases_Total', 'Hypoglycemia_Rate', 'Risk_Level']].copy()
    summary_table.columns = ['Location', 'Cases (Hypo/Total)', 'Hypoglycemia Rate', 'Risk Level']
    
    st.dataframe(summary_table, use_container_width=True)
    
    
    high_risk_locations = location_stats[location_stats['Risk_Ratio'] > 1.5]
    
    if not high_risk_locations.empty:
        st.error("🚨 **Critical Intervention Areas Identified**")
        
        for _, location in high_risk_locations.iterrows():
            st.markdown(f"""
            **{location['Location']}**: {location['mean']:.1%} rate 
            ({location['sum']}/{location['count']} cases) - 
            **{location['Risk_Ratio']:.1f}x higher risk**
            """)
        
        st.info("💡 **Immediate Actions:** Deploy additional monitoring resources, enhance staff training, review protocols")

def create_patient_analysis(df):
    
    
    st.markdown("### 👥 Patient Risk Factor Analysis")
    
    
    available_factors = []
    
    factor_mappings = [
        ('Age Group', 'Age_Group'),
        ('Kidney Function', 'Kidney_Status'),
        ('Diabetes Control- HbA1c', 'HbA1c_Control'),
        ('Gender', 'GenderDSC'),
        ('Ethnicity', 'EthnicDSC'),
        ('Episode Count Risk', 'Episode_Count'),
        
    ]
    
    for title, col_name in factor_mappings:
        if col_name in df.columns:
            available_factors.append((title, col_name))
    
    if not available_factors:
        st.warning("⚠️ No processed risk factors available. Showing correlation analysis:")
        
        
        with st.expander("🔍 Debug: Available Columns"):
            st.write("**All columns in dataset:**")
            st.write(list(df.columns))
        
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'Hypoglycemia']
        
        if len(numeric_cols) > 0:
            st.markdown("#### Correlation with Hypoglycemia")
            
            correlations = []
            for col in numeric_cols:
                try:
                    corr = df[col].corr(df['Hypoglycemia'])
                    if not pd.isna(corr):
                        correlations.append((col, corr))
                except:
                    continue
            
            if correlations:
                corr_df = pd.DataFrame(correlations, columns=['Feature', 'Correlation'])
                corr_df = corr_df.sort_values('Correlation', key=abs, ascending=False)
                
                fig = go.Figure(go.Bar(
                    x=corr_df['Correlation'],
                    y=corr_df['Feature'],
                    orientation='h',
                    marker_color=['#D55E00' if x > 0 else '#009E73' for x in corr_df['Correlation']]  # Orange-red for positive, green for negative
                ))
                
                fig.update_layout(
                    title="Feature Correlation with Hypoglycemia",
                    xaxis_title="Correlation Coefficient",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No valid correlations found")
        
        return
    
    
    st.markdown("#### Risk Factor Comparisons")
    
    n_factors = len(available_factors)
    
    if n_factors == 1:
        cols = [st.container()]
    elif n_factors == 2:
        cols = st.columns(2)
    elif n_factors == 3:
        cols = st.columns(3)
    else:
        cols = st.columns(2)  
    
    charts_created = 0
    for i, (title, col_name) in enumerate(available_factors[:6]):  
        try:
            
            risk_data = df.groupby(col_name)['Hypoglycemia'].agg(['count', 'mean']).reset_index()
            risk_data = risk_data[risk_data['count'] >= 5]  
            
            if not risk_data.empty:
                with cols[charts_created % len(cols)]:
                    st.markdown(f"##### {title}")
                    
                    fig = go.Figure(go.Bar(
                        x=risk_data[col_name],
                        y=risk_data['mean'] * 100,
                        marker_color='#D55E00',  
                        text=[f"{rate:.1%}<br>({count} cases)" 
                            for rate, count in zip(risk_data['mean'], risk_data['count'])],
                        textposition='auto'
                    ))
                    
                    
                    fig.add_hline(
                        y=df['Hypoglycemia'].mean() * 100,
                        line_dash="dash",
                        line_color="gray"
                    )
                    
                    fig.update_layout(
                        title=f"{title} Risk",
                        yaxis_title="Hypoglycemia Rate (%)",
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    charts_created += 1
            
        except Exception as e:
            st.error(f"Error creating chart for {title}: {e}")
    
    if charts_created == 0:
        st.info("No risk factor charts could be created with available data")


def create_summary_insights(df):
    
    
    st.markdown("### 📈 Summary Insights & Recommendations")
    
    
    st.markdown("#### 🔍 Key Findings")
    
    findings = []
    
    
    if 'Location' in df.columns:
        try:
            location_stats = df.groupby('Location')['Hypoglycemia'].agg(['count', 'mean']).reset_index()
            location_stats = location_stats[location_stats['count'] >= 5]
            high_risk_locs = location_stats[location_stats['mean'] > df['Hypoglycemia'].mean() * 1.5]
            
            if not high_risk_locs.empty:
                findings.append(f"🏥 **{len(high_risk_locs)} high-risk locations** identified with >1.5x average risk")
        except Exception as e:
            st.warning(f"Could not analyze location patterns: {e}")
    
    
    if 'Hour_of_Day' in df.columns:
        try:
            hourly_risk = df.groupby('Hour_of_Day')['Hypoglycemia'].mean()
            peak_hour = hourly_risk.idxmax()
            peak_risk = hourly_risk.max()
            
            if peak_risk > df['Hypoglycemia'].mean() * 1.3:
                findings.append(f"⏰ **Peak risk hour**: {peak_hour}:00 ({peak_risk:.1%} rate)")
        except Exception as e:
            st.warning(f"Could not analyze temporal patterns: {e}")
    
    
    if 'Is_Weekend' in df.columns:
        try:
            weekend_rate = df[df['Is_Weekend'] == 1]['Hypoglycemia'].mean()
            weekday_rate = df[df['Is_Weekend'] == 0]['Hypoglycemia'].mean()
            
            if abs(weekend_rate - weekday_rate) > 0.01:  # >1% difference
                diff = ((weekend_rate - weekday_rate) / weekday_rate * 100) if weekday_rate > 0 else 0
                findings.append(f"📅 **Weekend effect**: {diff:+.1f}% difference vs weekdays")
        except Exception as e:
            st.warning(f"Could not analyze weekend patterns: {e}")
    
    
    if 'Age_Category' in df.columns:
        try:
            
            age_data = df.dropna(subset=['Age_Category'])
            age_data = age_data[pd.to_numeric(age_data['Age_Category'], errors='coerce').notna()]
            
            if not age_data.empty:
                age_data['Age_Category'] = pd.to_numeric(age_data['Age_Category'])
                age_risk = age_data.groupby('Age_Category')['Hypoglycemia'].mean()
                
                if not age_risk.empty:
                    highest_risk_age = age_risk.idxmax()
                    age_labels = {0: 'Young', 1: 'Middle-aged', 2: 'Senior', 3: 'Elderly'}
                    if highest_risk_age in age_labels:
                        findings.append(f"👥 **Highest risk age group**: {age_labels[highest_risk_age]} ({age_risk.max():.1%} rate)")
        except Exception as e:
            st.warning(f"Could not analyze age patterns: {e}")
    
    for finding in findings:
        st.markdown(f"- {finding}")
    
    if not findings:
        st.info("Analysis complete - patterns within normal variation")
    
    
    st.markdown("#### 📤 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Export Summary Report"):
            summary_data = {
                'Metric': [
                    'Total Records',
                    'Hypoglycemia Cases',
                    'Overall Rate',
                    'High-Risk Locations',
                    'Peak Risk Hour'
                ],
                'Value': [
                    len(df),
                    df['Hypoglycemia'].sum(),
                    f"{df['Hypoglycemia'].mean():.2%}",
                    len(df.groupby('Location')['Hypoglycemia'].mean()[
                        df.groupby('Location')['Hypoglycemia'].mean() > df['Hypoglycemia'].mean()
                    ]) if 'Location' in df.columns else 'N/A',
                    f"{df.groupby('Hour_of_Day')['Hypoglycemia'].mean().idxmax()}:00" if 'Hour_of_Day' in df.columns else 'N/A'
                ]
            }
            
            summary_df = pd.DataFrame(summary_data)
            st.download_button(
                "📥 Download CSV",
                summary_df.to_csv(index=False),
                f"hypoglycemia_summary_{datetime.now().strftime('%Y%m%d')}.csv"
            )


def create_pattern_dashboard(df):
    
    st.title("📊 Hypoglycemia Pattern Analysis Dashboard")
    
    create_dashboard_metrics(df)
    st.markdown("---")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "🕐 Temporal Patterns", "📍 Location Analysis", 
        "👥 Patient Risk Factors", "📈 Summary & Insights"
    ])
    with tab1: create_temporal_analysis(df)
    with tab2: create_location_analysis(df)
    with tab3: create_patient_analysis(df)
    with tab4: create_summary_insights(df)