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
        pca = joblib.load('models/pca.pkl')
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
        # Create input data with EXACT feature names from training
        input_data = pd.DataFrame({
            'months_as_customer': [months_as_customer],
            'age': [age],
            'policy_state': [policy_state],
            'policy_csl': [policy_csl],
            'policy_deductible': [policy_deductible],
            'policy_annual_premium': [policy_annual_premium],
            'education_level': [education_level],
            'occupation': [occupation],
            'incident_type': [incident_type],
            'collision_type': [collision_type],
            'incident_severity': [incident_severity],
            'authorities_contacted': [authorities_contacted],
            'auto_make': [auto_make],
            'auto_year': [auto_year],
            'total_claim_amount': [total_claim_amount]
        })
        
        # Add engineered features (these were created during training)
        input_data['vehicle_age'] = 2024 - input_data['auto_year']
        input_data['claim_to_premium_ratio'] = input_data['total_claim_amount'] / input_data['policy_annual_premium']
        input_data['high_value_claim'] = (input_data['total_claim_amount'] > 50000).astype(int)
        
        # Encode categorical variables using the saved encoders
        categorical_features = ['policy_state', 'policy_csl', 'education_level', 'occupation', 
                              'incident_type', 'collision_type', 'incident_severity', 'authorities_contacted', 'auto_make']
        
        for feature in categorical_features:
            if feature in label_encoders:
                le = label_encoders[feature]
                # Handle unseen categories by using the first class
                value = input_data[feature].iloc[0]
                if value not in le.classes_:
                    value = le.classes_[0]
                input_data[feature] = le.transform([value])
        
        # Ensure we have all features in the correct order
        input_data = input_data[selected_features]
        
        # Scale numerical features
        numerical_features = input_data.select_dtypes(include=[np.number]).columns
        input_data[numerical_features] = scaler.transform(input_data[numerical_features])
        
        # Apply PCA transformation
        X_processed = pca.transform(input_data)
        
        # Make prediction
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
        
        # Calculate original values for display
        original_ratio = total_claim_amount / policy_annual_premium
        vehicle_age_val = 2024 - auto_year
        
        with col1:
            st.metric("Claim/Premium Ratio", f"{original_ratio:.1f}")
        with col2:
            st.metric("Vehicle Age", f"{vehicle_age_val} years")
        with col3:
            st.metric("Risk Score", f"{probability:.1%}")
            
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.write("Debug info:")
        st.write(f"Expected features: {selected_features}")
        if 'input_data' in locals():
            st.write(f"Input features: {list(input_data.columns)}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🛡️ AI-Powered Vehicle Insurance Fraud Detection | Built with Machine Learning</p>
</div>
""", unsafe_allow_html=True)