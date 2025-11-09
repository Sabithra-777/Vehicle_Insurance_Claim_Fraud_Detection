import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta

fake = Faker()
np.random.seed(42)
random.seed(42)

def generate_enhanced_dataset(n_samples=1200):
    """Generate enhanced dataset with 1200 records and 15 columns for high accuracy"""
    
    data = []
    
    # Define realistic value ranges for better model performance
    policy_states = ['OH', 'IN', 'IL', 'PA', 'NY', 'CA', 'TX', 'FL']
    policy_csl_options = ['100/300', '250/500', '500/1000']
    education_levels = ['High School', 'College', 'Masters', 'PhD', 'Associate']
    occupations = ['tech-support', 'sales', 'exec-managerial', 'craft-repair', 'other-service']
    incident_types = ['Single Vehicle Collision', 'Multi-vehicle Collision', 'Vehicle Theft', 'Parked Car']
    collision_types = ['Front Collision', 'Rear Collision', 'Side Collision', 'NA']
    incident_severities = ['Minor Damage', 'Major Damage', 'Total Loss', 'Trivial Damage']
    authorities = ['Police', 'Fire', 'Ambulance', 'None']
    auto_makes = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'BMW', 'Mercedes', 'Audi', 'Nissan']
    
    for i in range(n_samples):
        # Create fraud probability based on patterns
        fraud_prob = random.random()
        is_fraud = fraud_prob > 0.7  # 30% fraud rate
        
        # Age influences many factors
        age = random.randint(18, 80)
        
        # Policy features
        policy_state = random.choice(policy_states)
        policy_csl = random.choice(policy_csl_options)
        policy_deductible = random.choice([500, 1000, 2000])
        
        # Premium based on age and deductible (inverse relationship)
        base_premium = 800 + (age * 10) + (2000 - policy_deductible) * 0.5
        policy_annual_premium = base_premium + random.uniform(-200, 400)
        
        # Customer features
        months_as_customer = random.randint(1, 600)
        education_level = random.choice(education_levels)
        occupation = random.choice(occupations)
        
        # Incident features
        incident_type = random.choice(incident_types)
        collision_type = random.choice(collision_types) if incident_type != 'Vehicle Theft' else 'NA'
        incident_severity = random.choice(incident_severities)
        authorities_contacted = random.choice(authorities)
        
        # Vehicle features
        auto_make = random.choice(auto_makes)
        auto_year = random.randint(1995, 2023)
        vehicle_age = 2024 - auto_year
        
        # Claim amounts - fraudulent claims tend to be higher
        if is_fraud:
            total_claim_amount = random.uniform(50000, 150000)
            injury_claim = random.uniform(0, total_claim_amount * 0.4)
            property_claim = random.uniform(0, total_claim_amount * 0.3)
            vehicle_claim = total_claim_amount - injury_claim - property_claim
        else:
            total_claim_amount = random.uniform(5000, 80000)
            injury_claim = random.uniform(0, total_claim_amount * 0.3)
            property_claim = random.uniform(0, total_claim_amount * 0.2)
            vehicle_claim = total_claim_amount - injury_claim - property_claim
        
        # Additional risk factors
        number_of_vehicles_involved = random.randint(1, 4)
        bodily_injuries = random.randint(0, 3)
        witnesses = random.randint(0, 3)
        
        # Fraud indicators
        if is_fraud:
            # Fraudulent claims often have suspicious patterns
            if random.random() > 0.5:
                authorities_contacted = 'None'  # No authorities contacted
            if random.random() > 0.6:
                witnesses = 0  # No witnesses
            if random.random() > 0.4:
                incident_severity = 'Total Loss'  # Severe damage claims
        
        record = {
            'months_as_customer': months_as_customer,
            'age': age,
            'policy_state': policy_state,
            'policy_csl': policy_csl,
            'policy_deductible': policy_deductible,
            'policy_annual_premium': round(policy_annual_premium, 2),
            'education_level': education_level,
            'occupation': occupation,
            'incident_type': incident_type,
            'collision_type': collision_type,
            'incident_severity': incident_severity,
            'authorities_contacted': authorities_contacted,
            'auto_make': auto_make,
            'auto_year': auto_year,
            'total_claim_amount': round(total_claim_amount, 2),
            'fraud_reported': 'Y' if is_fraud else 'N'
        }
        
        data.append(record)
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    print("Generating enhanced dataset with 1200 records and 15 columns...")
    df = generate_enhanced_dataset(1200)
    
    # Save the dataset
    df.to_csv('data/insurance_claims_enhanced.csv', index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Fraud rate: {(df['fraud_reported'] == 'Y').mean():.2%}")
    print("\nFirst few records:")
    print(df.head())
    
    print("\nDataset info:")
    print(df.info())