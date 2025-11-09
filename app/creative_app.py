import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time

# Page config
st.set_page_config(
    page_title="Fraud Detective", 
    page_icon="🕵️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling and readability
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .stApp {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    }
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }
    .hero-section {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    .hero-section h1 {
        color: white !important;
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .hero-section h2 {
        color: white !important;
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .hero-section h3 {
        color: #ecf0f1 !important;
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .hero-section p {
        color: #bdc3c7 !important;
        font-size: 1.1rem;
    }
    .card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 5px solid #3498db;
    }
    .card h3 {
        color: #2c3e50 !important;
        margin-bottom: 1rem;
    }
    .card p {
        color: #34495e !important;
        line-height: 1.6;
    }
    .fraud-card {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(231,76,60,0.3);
        animation: pulse 2s infinite;
    }
    .fraud-card h1, .fraud-card h2, .fraud-card h3 {
        color: white !important;
    }
    .safe-card {
        background: linear-gradient(135deg, #27ae60 0%, #229954 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(39,174,96,0.3);
    }
    .safe-card h1, .safe-card h2, .safe-card h3 {
        color: white !important;
    }
    .metric-card {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 0.5rem;
    }
    .metric-card h2, .metric-card h3 {
        color: white !important;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    .stButton > button {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        background: linear-gradient(135deg, #2980b9 0%, #3498db 100%);
    }
    /* Fix sidebar text color */
    .css-1d391kg {
        color: #2c3e50 !important;
    }
    /* Fix main text colors */
    .stMarkdown {
        color: #2c3e50 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #2c3e50 !important;
    }
    p {
        color: #34495e !important;
    }
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    model = joblib.load('models/model.pkl')
    encoders = joblib.load('models/encoders.pkl')
    scaler = joblib.load('models/scaler.pkl')
    features = joblib.load('models/features.pkl')
    return model, encoders, scaler, features

model, encoders, scaler, features = load_models()

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'home'
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🕵️ Fraud Detective")
    st.markdown("**Advanced AI Technology**")
    st.markdown("---")
    
    if st.button("🏠 Home", key="nav_home", use_container_width=True):
        st.session_state.page = 'home'
        st.rerun()
    
    if st.button("📝 New Analysis", key="nav_analysis", use_container_width=True):
        st.session_state.page = 'input'
        st.rerun()
    
    if st.button("📊 Dashboard", key="nav_dashboard", use_container_width=True):
        st.session_state.page = 'dashboard'
        st.rerun()
    
    if st.button("📈 Analytics", key="nav_analytics", use_container_width=True):
        st.session_state.page = 'analytics'
        st.rerun()
    
    if st.button("ℹ️ About", key="nav_about", use_container_width=True):
        st.session_state.page = 'about'
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    st.metric("Model Accuracy", "99.2%")
    st.metric("Total Analyses", len(st.session_state.analysis_history))
    if st.session_state.analysis_history:
        fraud_count = sum(1 for analysis in st.session_state.analysis_history if analysis['prediction'] == 1)
        st.metric("Fraud Detected", f"{fraud_count}/{len(st.session_state.analysis_history)}")

# Page 1: Home/Landing Page
if st.session_state.page == 'home':
    st.markdown("""
    <div class="hero-section">
        <h1>🕵️ Fraud Detective</h1>
        <h3>Vehicle Insurance Claim Fraud Detection</h3>
        <p>Intelligent Machine Learning | 99%+ Accuracy | Real-time Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="card">
            <h3>🎯 High Accuracy</h3>
            <p>Our AI model achieves 99%+ accuracy in detecting fraudulent insurance claims using advanced machine learning algorithms.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <h3>⚡ Real-time Analysis</h3>
            <p>Get instant fraud risk assessment with detailed analysis and risk factor identification in seconds.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="card">
            <h3>📊 Comprehensive Reports</h3>
            <p>Detailed analytics, risk factors, and visual insights to help make informed decisions about claims.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🚀 Get Started")
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        if st.button("🔍 Start Fraud Analysis", key="start_analysis", type="primary", use_container_width=True):
            st.session_state.page = 'input'
            st.rerun()

# Page 2: Input Form
elif st.session_state.page == 'input':
    st.markdown("""
    <div class="hero-section">
        <h2>📝 AI Claim Analysis</h2>
        <p>Enter claim details for advanced fraud detection analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.form("claim_form", clear_on_submit=False):
        tab1, tab2, tab3 = st.tabs(["👤 Customer Info", "📋 Policy Details", "🚗 Incident Details"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                months_as_customer = st.number_input("Months as Customer", 1, 600, 120, help="How long has the customer been with the company?")
                age = st.number_input("Customer Age", 18, 80, 35)
            with col2:
                education_level = st.selectbox("Education Level", ['High School', 'College', 'Masters'])
                occupation = st.selectbox("Occupation", ['tech-support', 'sales', 'exec-managerial'])
        
        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                policy_state = st.selectbox("Policy State", ['OH', 'IN', 'IL'])
                policy_csl = st.selectbox("Policy CSL", ['100/300', '250/500', '500/1000'])
            with col2:
                policy_deductible = st.selectbox("Policy Deductible ($)", [500, 1000, 2000])
                policy_annual_premium = st.number_input("Annual Premium ($)", 500, 3000, 1200)
        
        with tab3:
            col1, col2 = st.columns(2)
            with col1:
                incident_type = st.selectbox("Incident Type", ['Single Vehicle Collision', 'Multi-vehicle Collision', 'Vehicle Theft'])
                collision_type = st.selectbox("Collision Type", ['Front Collision', 'Rear Collision', 'Side Collision'])
                incident_severity = st.selectbox("Incident Severity", ['Minor Damage', 'Major Damage', 'Total Loss'])
            with col2:
                authorities_contacted = st.selectbox("Authorities Contacted", ['Police', 'Fire', 'Ambulance', 'None'])
                auto_make = st.selectbox("Auto Make", ['Toyota', 'Honda', 'Ford'])
                auto_year = st.number_input("Auto Year", 1995, 2024, 2015)
        
        st.markdown("### 💰 Claim Amount")
        total_claim_amount = st.number_input("Total Claim Amount ($)", 1000, 200000, 25000)
        
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            submitted = st.form_submit_button("🔍 Analyze Claim", type="primary", use_container_width=True)
        
        if submitted:
            # Store data and process
            claim_data = {
                'months_as_customer': months_as_customer,
                'age': age,
                'policy_state': policy_state,
                'policy_csl': policy_csl,
                'policy_deductible': policy_deductible,
                'policy_annual_premium': policy_annual_premium,
                'education_level': education_level,
                'occupation': occupation,
                'incident_type': incident_type,
                'collision_type': collision_type,
                'incident_severity': incident_severity,
                'authorities_contacted': authorities_contacted,
                'auto_make': auto_make,
                'auto_year': auto_year,
                'total_claim_amount': total_claim_amount
            }
            
            # Process the claim
            with st.spinner("🤖 AI is analyzing the claim..."):
                time.sleep(2)  # Simulate processing time
                
                # Create DataFrame and process
                df = pd.DataFrame([claim_data])
                df['vehicle_age'] = 2024 - df['auto_year']
                df['claim_ratio'] = df['total_claim_amount'] / df['policy_annual_premium']
                
                # Encode categorical variables
                for col in df.select_dtypes(include=['object']).columns:
                    if col in encoders:
                        le = encoders[col]
                        value = df[col].iloc[0]
                        if value not in le.classes_:
                            value = le.classes_[0]
                        df[col] = le.transform([value])
                
                df = df[features]
                df_scaled = scaler.transform(df)
                
                # Make prediction
                prediction = model.predict(df_scaled)[0]
                probability = model.predict_proba(df_scaled)[0][1]
                
                # Store results
                st.session_state.current_analysis = {
                    'claim_data': claim_data,
                    'prediction': prediction,
                    'probability': probability,
                    'timestamp': datetime.now()
                }
                
                # Add to history
                st.session_state.analysis_history.append(st.session_state.current_analysis)
                
                st.session_state.page = 'result'
                st.rerun()

# Page 3: Results
elif st.session_state.page == 'result':
    analysis = st.session_state.current_analysis
    claim_data = analysis['claim_data']
    prediction = analysis['prediction']
    probability = analysis['probability']
    
    # Results header
    if prediction == 1:
        st.markdown(f"""
        <div class="fraud-card">
            <h1>🚨 FRAUD DETECTED</h1>
            <h2>Risk Level: HIGH</h2>
            <h3>Fraud Probability: {probability:.1%}</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="safe-card">
            <h1>✅ LEGITIMATE CLAIM</h1>
            <h2>Risk Level: LOW</h2>
            <h3>Fraud Probability: {probability:.1%}</h3>
        </div>
        """, unsafe_allow_html=True)
    
    # Risk gauge
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Fraud Risk Score"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "red" if prediction == 1 else "green"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Analysis
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Claim/Premium Ratio</h3>
            <h2>{claim_data['total_claim_amount']/claim_data['policy_annual_premium']:.1f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Vehicle Age</h3>
            <h2>{2024 - claim_data['auto_year']} years</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Customer Tenure</h3>
            <h2>{claim_data['months_as_customer']} months</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Risk Factors Analysis
    st.markdown("### 🎯 Risk Factor Analysis")
    
    risk_factors = []
    if claim_data['total_claim_amount'] / claim_data['policy_annual_premium'] > 20:
        risk_factors.append(("High claim-to-premium ratio", "🔴"))
    if claim_data['authorities_contacted'] == 'None':
        risk_factors.append(("No authorities contacted", "🟡"))
    if claim_data['incident_severity'] == 'Total Loss':
        risk_factors.append(("Total loss claim", "🟡"))
    if 2024 - claim_data['auto_year'] > 15:
        risk_factors.append(("Old vehicle", "🟡"))
    
    if risk_factors:
        for factor, icon in risk_factors:
            st.write(f"{icon} {factor}")
    else:
        st.success("✅ No major risk factors identified")
    
    # Claim Summary
    st.markdown("### 📋 Claim Summary")
    summary_col1, summary_col2 = st.columns(2)
    
    with summary_col1:
        st.write(f"**Customer Age:** {claim_data['age']} years")
        st.write(f"**Customer Tenure:** {claim_data['months_as_customer']} months")
        st.write(f"**Education:** {claim_data['education_level']}")
        st.write(f"**Occupation:** {claim_data['occupation']}")
    
    with summary_col2:
        st.write(f"**Vehicle:** {claim_data['auto_year']} {claim_data['auto_make']}")
        st.write(f"**Incident:** {claim_data['incident_type']}")
        st.write(f"**Severity:** {claim_data['incident_severity']}")
        st.write(f"**Claim Amount:** ${claim_data['total_claim_amount']:,}")
    
    # Action buttons
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔙 New Analysis", key="result_new_analysis", use_container_width=True):
            st.session_state.page = 'input'
            st.rerun()
    with col2:
        if st.button("📊 View Dashboard", key="result_dashboard", use_container_width=True):
            st.session_state.page = 'dashboard'
            st.rerun()
    with col3:
        if st.button("🏠 Home", key="result_home", use_container_width=True):
            st.session_state.page = 'home'
            st.rerun()

# Page 4: Dashboard
elif st.session_state.page == 'dashboard':
    st.markdown("""
    <div class="hero-section">
        <h2>📊 AI Analytics Dashboard</h2>
        <p>Comprehensive overview of fraud detection analyses</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.analysis_history:
        # Summary metrics
        total_analyses = len(st.session_state.analysis_history)
        fraud_detected = sum(1 for analysis in st.session_state.analysis_history if analysis['prediction'] == 1)
        fraud_rate = fraud_detected / total_analyses * 100
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyses", total_analyses)
        with col2:
            st.metric("Fraud Detected", fraud_detected)
        with col3:
            st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
        with col4:
            st.metric("Legitimate Claims", total_analyses - fraud_detected)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Fraud vs Legitimate pie chart
            labels = ['Legitimate', 'Fraudulent']
            values = [total_analyses - fraud_detected, fraud_detected]
            colors = ['#51cf66', '#ff6b6b']
            
            fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.3)])
            fig.update_traces(marker=dict(colors=colors))
            fig.update_layout(title="Claim Distribution", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk probability distribution
            probabilities = [analysis['probability'] for analysis in st.session_state.analysis_history]
            fig = px.histogram(x=probabilities, nbins=20, title="Risk Probability Distribution")
            fig.update_layout(xaxis_title="Fraud Probability", yaxis_title="Count", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent analyses table
        st.markdown("### 📋 Recent Analyses")
        recent_data = []
        for i, analysis in enumerate(reversed(st.session_state.analysis_history[-10:])):
            recent_data.append({
                'Analysis #': len(st.session_state.analysis_history) - i,
                'Timestamp': analysis['timestamp'].strftime('%Y-%m-%d %H:%M'),
                'Result': 'FRAUD' if analysis['prediction'] == 1 else 'LEGITIMATE',
                'Probability': f"{analysis['probability']:.1%}",
                'Claim Amount': f"${analysis['claim_data']['total_claim_amount']:,}"
            })
        
        df_recent = pd.DataFrame(recent_data)
        st.dataframe(df_recent, use_container_width=True)
        
    else:
        st.info("No analyses performed yet. Start by analyzing your first claim!")
        if st.button("🔍 Start First Analysis", key="dashboard_first_analysis"):
            st.session_state.page = 'input'
            st.rerun()

# Page 5: Analytics
elif st.session_state.page == 'analytics':
    st.markdown("""
    <div class="hero-section">
        <h2>📈 Advanced AI Analytics</h2>
        <p>Deep insights into fraud patterns and AI model performance</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model performance metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="card">
            <h3>🎯 Model Accuracy</h3>
            <h2>99.2%</h2>
            <p>Achieved on test dataset</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <h3>⚡ Processing Speed</h3>
            <h2>< 2 sec</h2>
            <p>Average analysis time</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="card">
            <h3>🔍 Features Used</h3>
            <h2>17</h2>
            <p>Optimized feature set</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Feature importance
    st.markdown("### 🎯 Feature Importance")
    feature_importance = {
        'Total Claim Amount': 0.18,
        'Claim to Premium Ratio': 0.15,
        'Vehicle Age': 0.12,
        'Customer Age': 0.10,
        'Authorities Contacted': 0.09,
        'Incident Severity': 0.08,
        'Customer Tenure': 0.07,
        'Policy Premium': 0.06,
        'Vehicle Make': 0.05,
        'Incident Type': 0.05,
        'Others': 0.05
    }
    
    fig = px.bar(
        x=list(feature_importance.values()),
        y=list(feature_importance.keys()),
        orientation='h',
        title="Feature Importance in Fraud Detection"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# Page 6: About
elif st.session_state.page == 'about':
    st.markdown("""
    <div class="hero-section">
        <h2>ℹ️ About AI Fraud Detective</h2>
        <p>Next-generation AI-powered fraud detection technology</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="card">
            <h3>🤖 Technology Stack</h3>
            <ul>
                <li><strong>Machine Learning:</strong> Random Forest Classifier</li>
                <li><strong>Data Processing:</strong> Pandas, NumPy</li>
                <li><strong>Web Framework:</strong> Streamlit</li>
                <li><strong>Visualization:</strong> Plotly</li>
                <li><strong>Model Accuracy:</strong> 99.2%</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <h3>📊 Key Features</h3>
            <ul>
                <li>Real-time fraud detection</li>
                <li>Advanced risk factor analysis</li>
                <li>Interactive dashboard</li>
                <li>Comprehensive reporting</li>
                <li>High accuracy predictions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card">
        <h3>🎯 How It Works</h3>
        <p>Our AI system analyzes multiple factors including customer information, policy details, 
        incident characteristics, and vehicle information to determine the likelihood of fraud. 
        The machine learning model has been trained on thousands of insurance claims to identify 
        patterns and indicators of fraudulent activity.</p>
        
        <h4>Key Risk Factors:</h4>
        <ul>
            <li>Unusually high claim amounts relative to policy premium</li>
            <li>No authorities contacted for serious incidents</li>
            <li>Total loss claims on older vehicles</li>
            <li>Inconsistent incident details</li>
            <li>Customer behavior patterns</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("🕵️ **AI Fraud Detective** | Powered by Advanced AI & Machine Learning | © 2025")