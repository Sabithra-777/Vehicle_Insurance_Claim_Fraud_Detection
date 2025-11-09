import joblib
import pandas as pd
import numpy as np

print("Testing Vehicle Insurance Fraud Detection System...")
print("="*50)

try:
    # Load models
    model = joblib.load('models/best_model.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    scaler = joblib.load('models/scaler.pkl')
    selected_features = joblib.load('models/selected_features.pkl')
    pca = joblib.load('models/pca.pkl')
    
    print("✓ All models loaded successfully")
    print(f"✓ Selected features: {len(selected_features)}")
    print(f"✓ Label encoders: {len(label_encoders)}")
    
    # Test prediction with sample data
    sample_data = {
        'months_as_customer': 120,
        'age': 35,
        'policy_state': 'OH',
        'policy_csl': '250/500',
        'policy_deductible': 1000,
        'policy_annual_premium': 1200.0,
        'education_level': 'College',
        'occupation': 'tech-support',
        'incident_type': 'Single Vehicle Collision',
        'collision_type': 'Front Collision',
        'incident_severity': 'Major Damage',
        'authorities_contacted': 'Police',
        'auto_make': 'Toyota',
        'auto_year': 2015,
        'total_claim_amount': 25000.0
    }
    
    # Create DataFrame
    df_input = pd.DataFrame([sample_data])
    
    # Add engineered features
    df_input['vehicle_age'] = 2024 - df_input['auto_year']
    df_input['claim_to_premium_ratio'] = df_input['total_claim_amount'] / df_input['policy_annual_premium']
    df_input['high_value_claim'] = (df_input['total_claim_amount'] > 50000).astype(int)
    
    # Encode categorical variables
    categorical_cols = df_input.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col in label_encoders:
            le = label_encoders[col]
            df_input[col] = df_input[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df_input[col] = le.transform(df_input[col])
    
    # Ensure we have all features
    for feature in selected_features:
        if feature not in df_input.columns:
            df_input[feature] = 0
    
    # Select and order features
    df_selected = df_input[selected_features]
    
    # Scale features
    numerical_cols = df_selected.select_dtypes(include=['int64', 'float64']).columns
    df_selected[numerical_cols] = scaler.transform(df_selected[numerical_cols])
    
    # Apply PCA
    X_processed = pca.transform(df_selected)
    
    # Make prediction
    prediction = model.predict(X_processed)[0]
    probability = model.predict_proba(X_processed)[0][1]
    
    print(f"\n✓ Test prediction successful!")
    print(f"  Prediction: {'FRAUD' if prediction == 1 else 'LEGITIMATE'}")
    print(f"  Fraud Probability: {probability:.3f}")
    
    print(f"\n🎉 System is ready!")
    print(f"To launch the web application, run:")
    print(f"streamlit run app/professional_app.py")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()