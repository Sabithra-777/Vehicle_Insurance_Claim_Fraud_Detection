import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_and_preprocess_data():
    """Load and preprocess the enhanced insurance claims data"""
    
    print("Loading enhanced dataset...")
    df = pd.read_csv('data/insurance_claims_enhanced.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Fraud rate: {(df['fraud_reported'] == 'Y').mean():.2%}")
    
    # Handle missing values
    df = df.dropna()
    
    # Create additional engineered features for better accuracy
    df['vehicle_age'] = 2024 - df['auto_year']
    df['claim_to_premium_ratio'] = df['total_claim_amount'] / df['policy_annual_premium']
    df['customer_loyalty_score'] = np.log1p(df['months_as_customer'])
    df['high_value_claim'] = (df['total_claim_amount'] > df['total_claim_amount'].quantile(0.75)).astype(int)
    df['young_driver'] = (df['age'] < 25).astype(int)
    df['senior_driver'] = (df['age'] > 65).astype(int)
    df['old_vehicle'] = (df['vehicle_age'] > 15).astype(int)
    df['no_authorities'] = (df['authorities_contacted'] == 'None').astype(int)
    df['total_loss'] = (df['incident_severity'] == 'Total Loss').astype(int)
    df['vehicle_theft'] = (df['incident_type'] == 'Vehicle Theft').astype(int)
    
    # Separate features and target
    target_col = 'fraud_reported'
    feature_cols = [col for col in df.columns if col != target_col]
    
    X = df[feature_cols].copy()
    y = df[target_col].apply(lambda x: 1 if x == 'Y' else 0)
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"Categorical columns: {categorical_cols}")
    print(f"Numerical columns: {numerical_cols}")
    
    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    # Save preprocessing objects
    os.makedirs('models', exist_ok=True)
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(X.columns.tolist(), 'models/feature_columns.pkl')
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training fraud rate: {y_train.mean():.2%}")
    print(f"Test fraud rate: {y_test.mean():.2%}")
    
    # Save processed data
    os.makedirs('data', exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv('data/train_processed.csv', index=False)
    pd.concat([X_test, y_test], axis=1).to_csv('data/test_processed.csv', index=False)
    
    return X_train, X_test, y_train, y_test, label_encoders, scaler

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, label_encoders, scaler = load_and_preprocess_data()
    print("Data preprocessing completed successfully!")