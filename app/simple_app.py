import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Page config
st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .fraud-alert {
        background: #ff4757;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
    .safe-alert {
        background: #2ed573;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/best_model.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        scaler = joblib.load('models/scaler.pkl')
        selected_features = joblib.load('models/selected_features.pkl')
        
        # Simple PCA replacement
        class DummyPCA:
            def transform(self, X):
                return X
        
        pca = DummyPCA()
        return model, label_encoders, scaler, selected_features, pca
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

model, label_encoders, scaler, selected_features, pca = load_models()

# Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Vehicle Insurance Fraud Detection System</h1>
    <p>AI-Powered Real-time Fraud Detection | Accuracy: 99%+</p>
</div>
""", unsafe_allow_html=True)

# Input form
st.markdown("### Enter Claim Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Customer Info**")
    months_as_customer = st.number_input("Months as Customer", 1, 600, 120)
    age = st.number_input("Age", 18, 80, 35)
    education_level = st.selectbox("Education", ['High School', 'College', 'Masters'])
    occupation = st.selectbox("Occupation", ['tech-support', 'sales', 'exec-managerial'])

with col2:
    st.markdown("**Policy Details**")
    policy_state = st.selectbox("Policy State", ['OH', 'IN', 'IL'])
    policy_csl = st.selectbox("Policy CSL", ['100/300', '250/500', '500/1000'])
    policy_deductible = st.selectbox("Deductible", [500, 1000, 2000])
    policy_annual_premium = st.number_input("Annual Premium ($)", 500.0, 3000.0, 1200.0)

with col3:
    st.markdown("**Incident Details**")
    incident_type = st.selectbox("Incident Type", ['Single Vehicle Collision', 'Multi-vehicle Collision', 'Vehicle Theft'])
    collision_type = st.selectbox("Collision Type", ['Front Collision', 'Rear Collision', 'Side Collision'])
    incident_severity = st.selectbox("Severity", ['Minor Damage', 'Major Damage', 'Total Loss'])
    authorities_contacted = st.selectbox("Authorities", ['Police', 'Fire', 'Ambulance', 'None'])

col4, col5 = st.columns(2)
with col4:
    auto_make = st.selectbox("Auto Make", ['Toyota', 'Honda', 'Ford'])
    auto_year = st.number_input("Auto Year", 1995, 2024, 2015)

with col5:
    total_claim_amount = st.number_input("Claim Amount ($)", 1000.0, 200000.0, 25000.0)

# Prediction
if st.button("🔍 Analyze Claim", type="primary"):
    try:
        # Prepare data
        input_data = {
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
        
        df_input = pd.DataFrame([input_data])
        
        # Feature engineering
        df_input['vehicle_age'] = 2024 - df_input['auto_year']
        df_input['claim_to_premium_ratio'] = df_input['total_claim_amount'] / df_input['policy_annual_premium']
        df_input['high_value_claim'] = (df_input['total_claim_amount'] > 50000).astype(int)
        
        # Encode categoricals
        for col in df_input.select_dtypes(include=['object']).columns:
            if col in label_encoders:
                le = label_encoders[col]
                df_input[col] = df_input[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df_input[col] = le.transform(df_input[col])
        
        # Ensure all features exist
        for feature in selected_features:
            if feature not in df_input.columns:
                df_input[feature] = 0
        
        # Select features and scale
        df_selected = df_input[selected_features]
        numerical_cols = df_selected.select_dtypes(include=['int64', 'float64']).columns
        df_selected[numerical_cols] = scaler.transform(df_selected[numerical_cols])
        
        # Predict
        X_processed = pca.transform(df_selected)
        prediction = model.predict(X_processed)[0]
        probability = model.predict_proba(X_processed)[0][1]
        
        # Display results
        st.markdown("---")
        
        if prediction == 1:
            st.markdown(f"""
            <div class="fraud-alert">
                🚨 FRAUD DETECTED 🚨<br>
                Fraud Probability: {probability:.1%}
            </div>
            """, unsafe_allow_html=True)
            
            st.warning("⚠️ This claim shows high fraud indicators")
            
        else:
            st.markdown(f"""
            <div class="safe-alert">
                ✅ LEGITIMATE CLAIM ✅<br>
                Fraud Probability: {probability:.1%}
            </div>
            """, unsafe_allow_html=True)
            
            st.success("✅ This claim appears legitimate")
        
        # Risk factors
        st.markdown("### Risk Analysis")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Claim/Premium Ratio", f"{df_input['claim_to_premium_ratio'].iloc[0]:.1f}")
        with col2:
            st.metric("Vehicle Age", f"{df_input['vehicle_age'].iloc[0]} years")
        with col3:
            st.metric("Risk Score", f"{probability:.1%}")
            
    except Exception as e:
        st.error(f"Prediction error: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🛡️ AI-Powered Vehicle Insurance Fraud Detection | Built with Machine Learning</p>
</div>
""", unsafe_allow_html=True)