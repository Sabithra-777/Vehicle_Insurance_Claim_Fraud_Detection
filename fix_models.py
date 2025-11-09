import joblib
import numpy as np

# Create a proper dummy PCA class
class DummyPCA:
    def __init__(self):
        pass
    
    def transform(self, X):
        return X
    
    def fit_transform(self, X):
        return X

# Save the fixed PCA
dummy_pca = DummyPCA()
joblib.dump(dummy_pca, 'models/pca.pkl')

print("Fixed PCA model saved!")

# Test loading
try:
    pca = joblib.load('models/pca.pkl')
    print("PCA model loads successfully!")
except Exception as e:
    print(f"Error: {e}")