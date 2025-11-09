import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load models and preprocessors
try:
    model = joblib.load('best_model.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    scaler = joblib.load('scaler.pkl')
    pca = joblib.load('pca.pkl')
    pca_columns = joblib.load('pca_columns.pkl')  # original training column order
except FileNotFoundError:
    st.error("Model files not found. Please run the training script first: python src/train.py")
    st.stop()

st.title("Vehicle Insurance Claim Fraud Detection")
st.write("Enter the claim details to predict if it's fraudulent.")

# --- Input fields ---
policy_state = st.selectbox("Policy State", ['OH', 'IN', 'IL'])
policy_csl = st.selectbox("Policy CSL", ['100/300', '250/500', '500/1000'])
insured_sex = st.selectbox("Insured Sex", ['MALE', 'FEMALE'])
insured_education_level = st.selectbox("Education Level", ['JD', 'High School', 'College', 'Masters', 'Associate', 'MD', 'PhD'])
insured_occupation = st.selectbox("Occupation", ['craft-repair', 'machine-op-inspct', 'sales', 'armed-forces', 'tech-support', 
                                                 'prof-specialty', 'other-service', 'priv-house-serv', 'exec-managerial', 
                                                 'protective-serv', 'handlers-cleaners', 'adm-clerical', 'farming-fishing', 
                                                 'transport-moving'])
insured_hobbies = st.selectbox("Hobbies", ['sleeping', 'reading', 'board-games', 'bungie-jumping', 'base-jumping', 'golf', 
                                           'camping', 'dancing', 'skydiving', 'movies', 'hiking', 'yachting', 'paintball', 
                                           'chess', 'kayaking', 'polo', 'basketball', 'video-games', 'cross-fit', 'exercise'])
insured_relationship = st.selectbox("Relationship", ['husband', 'other-relative', 'own-child', 'unmarried', 'wife', 'not-in-family'])
incident_type = st.selectbox("Incident Type", ['Single Vehicle Collision', 'Vehicle Theft', 'Multi-vehicle Collision', 'Parked Car'])
collision_type = st.selectbox("Collision Type", ['Side Collision', 'Rear Collision', 'Front Collision', 'NA'])
incident_severity = st.selectbox("Incident Severity", ['Major Damage', 'Minor Damage', 'Total Loss', 'Trivial Damage'])
authorities_contacted = st.selectbox("Authorities Contacted", ['Police', 'Fire', 'Ambulance', 'None', 'Other'])
incident_state = st.selectbox("Incident State", ['SC', 'VA', 'NY', 'OH', 'WV', 'NC', 'PA', 'TN', 'GA', 'FL', 'MD', 'AL', 'AR', 
                                                 'OK', 'LA', 'TX', 'DE', 'NJ', 'CA', 'ME', 'ID', 'MA', 'NE', 'MS', 'UT', 
                                                 'WI', 'OR', 'KY', 'MT', 'NV', 'CO', 'DC', 'NM', 'AK', 'WY', 'HI', 'VT', 
                                                 'NH', 'SD', 'WA', 'CT', 'RI'])
incident_city = st.text_input("Incident City", "Columbus")
property_damage = st.selectbox("Property Damage", ['YES', 'NO', '?'])
police_report_available = st.selectbox("Police Report Available", ['YES', 'NO', '?'])
auto_make = st.selectbox("Auto Make", ['Saab', 'Mercedes', 'Dodge', 'Chevrolet', 'Accura', 'Nissan', 'Jeep', 'Ford', 
                                      'BMW', 'Toyota', 'Audi', 'Volkswagen', 'Honda'])

months_as_customer = st.number_input("Months as Customer", min_value=0, value=100)
age = st.number_input("Age", min_value=0, value=40)
policy_deductable = st.number_input("Policy Deductable", min_value=0, value=1000)
policy_annual_premium = st.number_input("Policy Annual Premium", min_value=0.0, value=1400.0)
umbrella_limit = st.number_input("Umbrella Limit", min_value=0, value=0)
capital_gains = st.number_input("Capital Gains", min_value=-100000, value=0)
capital_loss = st.number_input("Capital Loss", min_value=-100000, value=0)
incident_hour_of_the_day = st.number_input("Incident Hour", min_value=0, max_value=23, value=12)
number_of_vehicles_involved = st.number_input("Number of Vehicles Involved", min_value=1, value=1)
bodily_injuries = st.number_input("Bodily Injuries", min_value=0, value=0)
witnesses = st.number_input("Witnesses", min_value=0, value=0)
total_claim_amount = st.number_input("Total Claim Amount", min_value=0.0, value=50000.0)
injury_claim = st.number_input("Injury Claim", min_value=0.0, value=0.0)
property_claim = st.number_input("Property Claim", min_value=0.0, value=0.0)
vehicle_claim = st.number_input("Vehicle Claim", min_value=0.0, value=50000.0)
auto_year = st.number_input("Auto Year", min_value=1990, max_value=2023, value=2010)

if st.button("Predict Fraud"):

    # Prepare input
    input_data = {
        'policy_state': policy_state,
        'policy_csl': policy_csl,
        'insured_sex': insured_sex,
        'insured_education_level': insured_education_level,
        'insured_occupation': insured_occupation,
        'insured_hobbies': insured_hobbies,
        'insured_relationship': insured_relationship,
        'incident_type': incident_type,
        'collision_type': collision_type,
        'incident_severity': incident_severity,
        'authorities_contacted': authorities_contacted,
        'incident_state': incident_state,
        'incident_city': incident_city,
        'property_damage': property_damage,
        'police_report_available': police_report_available,
        'auto_make': auto_make,
        'months_as_customer': months_as_customer,
        'age': age,
        'policy_deductable': policy_deductable,
        'policy_annual_premium': policy_annual_premium,
        'umbrella_limit': umbrella_limit,
        'capital-gains': capital_gains,
        'capital-loss': capital_loss,
        'incident_hour_of_the_day': incident_hour_of_the_day,
        'number_of_vehicles_involved': number_of_vehicles_involved,
        'bodily_injuries': bodily_injuries,
        'witnesses': witnesses,
        'total_claim_amount': total_claim_amount,
        'injury_claim': injury_claim,
        'property_claim': property_claim,
        'vehicle_claim': vehicle_claim,
        'auto_year': auto_year
    }

    df_input = pd.DataFrame([input_data])

    # Encode categorical safely
    cat_cols = ['policy_state', 'policy_csl', 'insured_sex', 'insured_education_level', 'insured_occupation', 
                'insured_hobbies', 'insured_relationship', 'incident_type', 'collision_type', 'incident_severity', 
                'authorities_contacted', 'incident_state', 'incident_city', 'property_damage', 
                'police_report_available', 'auto_make']

    for col in cat_cols:
        if col in df_input.columns:
            le = label_encoders.get(col)
            if le is not None:
                # For unseen categories, map to a new class or 0
                df_input[col] = df_input[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df_input[col] = le.transform(df_input[col])

    # Ensure all columns exist and correct order
    for col in pca_columns:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[pca_columns]

    # Scale numeric features
    num_cols = ['months_as_customer', 'age', 'policy_deductable', 'policy_annual_premium', 
                'umbrella_limit', 'capital-gains', 'capital-loss', 'incident_hour_of_the_day', 
                'number_of_vehicles_involved', 'bodily_injuries', 'witnesses', 'total_claim_amount', 
                'injury_claim', 'property_claim', 'vehicle_claim', 'auto_year']
    df_input[num_cols] = scaler.transform(df_input[num_cols])

    # PCA transform
    X_input = pca.transform(df_input)

    # Prediction
    prediction = model.predict(X_input)[0]
    probability = model.predict_proba(X_input)[0][1]

    if prediction == 1:
        st.error(f"Fraudulent Claim Detected! Probability: {probability:.2f}")
    else:
        st.success(f"Legitimate Claim. Probability of Fraud: {probability:.2f}")
