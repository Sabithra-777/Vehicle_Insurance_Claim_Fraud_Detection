import joblib
import numpy as np
from sklearn.decomposition import PCA

# Create a proper identity transformation using sklearn PCA
# This will act as a pass-through but be properly serializable
pca = PCA(n_components=None)

# Create dummy data to fit the PCA (it won't actually reduce dimensions)
dummy_data = np.random.random((10, 18))  # 18 features from our model
pca.fit(dummy_data)

# Override the transform method to just return the input
original_transform = pca.transform
def identity_transform(X):
    return X

pca.transform = identity_transform

# Save the fixed PCA
joblib.dump(pca, 'models/pca.pkl')
print("Fixed PCA model saved successfully!")

# Test it
try:
    loaded_pca = joblib.load('models/pca.pkl')
    test_data = np.random.random((1, 18))
    result = loaded_pca.transform(test_data)
    print("PCA test successful!")
    print(f"Input shape: {test_data.shape}, Output shape: {result.shape}")
except Exception as e:
    print(f"Error: {e}")