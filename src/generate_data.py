import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()

def generate_synthetic_data(num_records=1200):
    """
    Generate synthetic vehicle insurance claim data with 1200 records and 15+ columns.
    """
    data = []

    for _ in range(num_records):
        record = {
            'months_as_customer': random.randint(1, 600),
            'age': random.randint(18, 80),
            'policy_number': fake.unique.random_int(min=100000, max=999999),
            'policy_bind_date': fake.date_between(start_date='-10y', end_date='today').strftime('%m/%d/%Y'),
            'policy_state': random.choice(['OH', 'IN', 'IL']),
            'policy_csl': random.choice(['100/300', '250/500', '500/1000']),
            'policy_deductable': random.choice([500, 1000, 2000]),
            'policy_annual_premium': round(random.uniform(500, 2000), 2),
            'umbrella_limit': random.choice([0, 1000000, 2000000, 3000000, 4000000, 5000000]),
            'insured_zip': fake.zipcode(),
            'insured_sex': random.choice(['MALE', 'FEMALE']),
            'insured_education_level': random.choice(['JD', 'High School', 'College', 'Masters', 'Associate', 'MD', 'PhD']),
            'insured_occupation': random.choice(['craft-repair', 'machine-op-inspct', 'sales', 'armed-forces', 'tech-support', 'prof-specialty', 'other-service', 'priv-house-serv', 'exec-managerial', 'protective-serv', 'handlers-cleaners', 'adm-clerical', 'farming-fishing', 'transport-moving']),
            'insured_hobbies': random.choice(['chess', 'cross-fit', 'other']),
            'insured_relationship': random.choice(['own-child', 'other-relative', 'not-in-family', 'husband', 'wife', 'unmarried']),
            'capital-gains': random.randint(0, 100000),
            'capital-loss': random.randint(-100000, 0),
            'incident_date': fake.date_between(start_date='-1y', end_date='today').strftime('%m/%d/%Y'),
            'incident_type': random.choice(['Single Vehicle Collision', 'Vehicle Theft', 'Multi-vehicle Collision', 'Parked Car']),
            'collision_type': random.choice(['Side Collision', 'Rear Collision', 'Front Collision', 'NA']),
            'incident_severity': random.choice(['Major Damage', 'Minor Damage', 'Total Loss', 'Trivial Damage']),
            'authorities_contacted': random.choice(['Police', 'Fire', 'Ambulance', 'Other', 'None']),
            'incident_state': random.choice(['SC', 'VA', 'NY', 'OH', 'WV', 'NC', 'PA']),
            'incident_city': random.choice(['Springfield', 'Arlington', 'Columbus', 'Hillsdale', 'Riverwood']),
            'incident_hour_of_the_day': random.randint(0, 23),
            'number_of_vehicles_involved': random.randint(1, 4),
            'property_damage': random.choice(['YES', 'NO', '?']),
            'bodily_injuries': random.randint(0, 2),
            'witnesses': random.randint(0, 3),
            'police_report_available': random.choice(['YES', 'NO', '?']),
            'total_claim_amount': random.randint(1000, 100000),
            'injury_claim': random.randint(0, 50000),
            'property_claim': random.randint(0, 50000),
            'vehicle_claim': random.randint(0, 50000),
            'auto_make': random.choice(['Saab', 'Mercedes', 'Dodge', 'Chevrolet', 'Accura', 'Nissan', 'Audi', 'Toyota', 'Ford', 'Suburu', 'BMW', 'Jeep', 'Honda', 'Volkswagen']),
            'auto_model': random.choice(['92x', 'E400', 'RAM', 'Tahoe', 'RSX', '95', 'Pathfinder', 'A5', 'Camry', 'F150', 'A3', 'Highlander', 'Neon', 'MDX', 'Maxima', 'Legacy', 'TL', 'Corolla', '3 Series', 'CRV', 'Passat', '92x', 'Forrestor', 'Escape', 'Jetta', 'Wrangler', 'Civic', 'X5', 'Silverado', 'Fusion']),
            'auto_year': random.randint(1995, 2015),
            'fraud_reported': random.choice(['Y', 'N'])  # Target variable
        }
        data.append(record)

    df = pd.DataFrame(data)
    df.to_csv('data/insurance_claims.csv', index=False)
    print(f"Synthetic dataset generated with {num_records} records and {len(df.columns)} columns.")

if __name__ == "__main__":
    generate_synthetic_data()
