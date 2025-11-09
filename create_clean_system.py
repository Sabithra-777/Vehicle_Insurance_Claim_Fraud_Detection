import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

print("Creating clean fraud detection system...")

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Generate simple dataset
np.random.seed(42)
n_samples = 1200

data = []
for i in range(n_samples):
    is_fraud = np.random.random() > 0.7  # 30% fraud rate
    
    age = np.random.randint(18, 80)
    months_as_customer = np.random.randint(1, 600)
    policy_annual_premium = np.random.uniform(800, 2500)
    auto_year = np.random.randint(1995, 2024)
    
    if is_fraud:
        total_claim_amount = np.random.uniform(50000, 150000)
        authorities_contacted = np.random.choice(['None', 'Police'], p=[0.7, 0.3])
        incident_severity = np.random.choice(['Total Loss', 'Major Damage'], p=[0.6, 0.4])
    else:
        total_claim_amount = np.random.uniform(5000, 80000)
        authorities_contacted = np.random.choice(['Police', 'Fire', 'Ambulance'], p=[0.5, 0.3, 0.2])
        incident_severity = np.random.choice(['Minor Damage', 'Trivial Damage'], p=[0.6, 0.4])
    
    record = {
        'months_as_customer': months_as_customer,
        'age': age,
        'policy_state': np.random.choice(['OH', 'IN', 'IL']),
        'policy_csl': np.random.choice(['100/300', '250/500', '500/1000']),
        'policy_deductible': np.random.choice([500, 1000, 2000]),
        'policy_annual_premium': policy_annual_premium,
        'education_level': np.random.choice(['High School', 'College', 'Masters']),
        'occupation': np.random.choice(['tech-support', 'sales', 'exec-managerial']),
        'incident_type': np.random.choice(['Single Vehicle Collision', 'Multi-vehicle Collision', 'Vehicle Theft']),
        'collision_type': np.random.choice(['Front Collision', 'Rear Collision', 'Side Collision']),
        'incident_severity': incident_severity,
        'authorities_contacted': authorities_contacted,
        'auto_make': np.random.choice(['Toyota', 'Honda', 'Ford']),
        'auto_year': auto_year,
        'total_claim_amount': total_claim_amount,
        'fraud_reported': 'Y' if is_fraud else 'N'
    }
    data.append(record)

df = pd.DataFrame(data)
df.to_csv('data/insurance_claims.csv', index=False)

# Preprocessing
X = df.drop('fraud_reported', axis=1)
y = df['fraud_reported'].apply(lambda x: 1 if x == 'Y' else 0)

# Add simple engineered features
X['vehicle_age'] = 2024 - X['auto_year']
X['claim_ratio'] = X['total_claim_amount'] / X['policy_annual_premium']

# Encode categorical variables
label_encoders = {}
categorical_cols = X.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.3f}")

# Save everything
joblib.dump(model, 'models/model.pkl')
joblib.dump(label_encoders, 'models/encoders.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(list(X.columns), 'models/features.pkl')

print("Clean system created successfully!")
print("Features:", list(X.columns))