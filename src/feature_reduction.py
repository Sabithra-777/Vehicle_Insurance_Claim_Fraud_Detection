import pandas as pd
from sklearn.decomposition import PCA
import joblib

def reduce_features(input_path='data/processed_data.csv', output_path='data/reduced_data.csv', n_components=10):
    """
    Applies PCA for feature reduction to reduce dimensionality while retaining variance.
    """
    df = pd.read_csv(input_path)
    X = df.drop('fraud_reported', axis=1)
    y = df['fraud_reported']

    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)

    df_reduced = pd.DataFrame(X_reduced, columns=[f'PC{i+1}' for i in range(n_components)])
    df_reduced['fraud_reported'] = y

    # Save PCA model
    joblib.dump(pca, 'pca.pkl')

    # Save reduced data
    df_reduced.to_csv(output_path, index=False)
    print(f"Features reduced to {n_components} components and saved to {output_path}")

if __name__ == "__main__":
    reduce_features()
