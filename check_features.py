import joblib

# Load and check the actual feature names
selected_features = joblib.load('models/selected_features.pkl')
print("Selected features:")
for i, feature in enumerate(selected_features):
    print(f"{i+1}. {feature}")

print(f"\nTotal features: {len(selected_features)}")

# Also check label encoders
label_encoders = joblib.load('models/label_encoders.pkl')
print(f"\nLabel encoders available:")
for key in label_encoders.keys():
    print(f"- {key}")