import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

def preprocess_data(input_path='data/insurance_claims.csv', output_path='data/processed_data.csv'):
    """
    Preprocesses the dataset: drops unnecessary columns, handles missing values,
    encodes categorical features, scales numerical features.
    """
    df = pd.read_csv(input_path)

    # Drop unnecessary columns
    drop_cols = ['policy_number', 'policy_bind_date', 'incident_date', 'incident_location', 'insured_zip', 'auto_model']
    df = df.drop(drop_cols, axis=1, errors='ignore')

    # Handle missing values (fill with mode for categorical, mean for numerical)
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)

    # Encode categorical features
    cat_cols = ['policy_state', 'policy_csl', 'insured_sex', 'insured_education_level', 'insured_occupation',
                'insured_hobbies', 'insured_relationship', 'incident_type', 'collision_type', 'incident_severity',
                'authorities_contacted', 'incident_state', 'incident_city', 'property_damage', 'police_report_available', 'auto_make']
    label_encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    # Scale numerical features
    num_cols = ['months_as_customer', 'age', 'policy_deductable', 'policy_annual_premium', 'umbrella_limit',
                'capital-gains', 'capital-loss', 'incident_hour_of_the_day', 'number_of_vehicles_involved',
                'bodily_injuries', 'witnesses', 'total_claim_amount', 'injury_claim', 'property_claim', 'vehicle_claim', 'auto_year']
    num_cols = [col for col in num_cols if col in df.columns]
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Save encoders and scaler
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(scaler, 'scaler.pkl')

    # Save processed data
    df.to_csv(output_path, index=False)
    print("Data preprocessed and saved to", output_path)

if __name__ == "__main__":
    preprocess_data()
