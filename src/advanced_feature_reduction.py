import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def perform_feature_reduction():
    """Perform advanced feature reduction using multiple techniques"""
    
    print("Loading processed training data...")
    train_data = pd.read_csv('data/train_processed.csv')
    
    # Separate features and target
    X_train = train_data.drop('fraud_reported', axis=1)
    y_train = train_data['fraud_reported']
    
    print(f"Original feature count: {X_train.shape[1]}")
    
    # Method 1: Statistical Feature Selection (SelectKBest)
    print("\n1. Statistical Feature Selection...")
    selector_stats = SelectKBest(score_func=f_classif, k=15)
    X_selected_stats = selector_stats.fit_transform(X_train, y_train)
    selected_features_stats = X_train.columns[selector_stats.get_support()].tolist()
    
    print(f"Selected features (Statistical): {selected_features_stats}")
    
    # Method 2: Random Forest Feature Importance
    print("\n2. Random Forest Feature Importance...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top 15 Important Features:")
    print(feature_importance.head(15))
    
    # Select top 15 features
    top_features_rf = feature_importance.head(15)['feature'].tolist()
    
    # Method 3: Recursive Feature Elimination (RFE)
    print("\n3. Recursive Feature Elimination...")
    rfe = RFE(estimator=RandomForestClassifier(n_estimators=50, random_state=42), n_features_to_select=15)
    rfe.fit(X_train, y_train)
    selected_features_rfe = X_train.columns[rfe.support_].tolist()
    
    print(f"Selected features (RFE): {selected_features_rfe}")
    
    # Combine all methods and select most frequently chosen features
    all_selected = selected_features_stats + top_features_rf + selected_features_rfe
    feature_counts = pd.Series(all_selected).value_counts()
    
    # Select features that appear in at least 2 methods
    final_features = feature_counts[feature_counts >= 2].index.tolist()
    
    # If we have fewer than 12 features, add the most important ones
    if len(final_features) < 12:
        remaining_features = [f for f in top_features_rf if f not in final_features]
        final_features.extend(remaining_features[:12-len(final_features)])
    
    # Limit to top 12 features for optimal performance
    final_features = final_features[:12]
    
    print(f"\nFinal selected features ({len(final_features)}): {final_features}")
    
    # Apply PCA for additional dimensionality reduction
    print("\n4. Applying PCA for final optimization...")
    X_selected = X_train[final_features]
    
    # Use PCA to reduce to 10 components (optimal for this dataset size)
    pca = PCA(n_components=10, random_state=42)
    X_pca = pca.fit_transform(X_selected)
    
    # Check explained variance
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"Explained variance ratio: {explained_variance_ratio}")
    print(f"Cumulative explained variance: {cumulative_variance}")
    print(f"Total variance explained: {cumulative_variance[-1]:.4f}")
    
    # Create feature names for PCA components
    pca_feature_names = [f'PC{i+1}' for i in range(10)]
    
    # Save the reduced training data
    X_pca_df = pd.DataFrame(X_pca, columns=pca_feature_names, index=X_train.index)
    reduced_train_data = pd.concat([X_pca_df, y_train], axis=1)
    reduced_train_data.to_csv('data/train_reduced.csv', index=False)
    
    # Process test data with the same transformations
    print("\nProcessing test data...")
    test_data = pd.read_csv('data/test_processed.csv')
    X_test = test_data.drop('fraud_reported', axis=1)
    y_test = test_data['fraud_reported']
    
    X_test_selected = X_test[final_features]
    X_test_pca = pca.transform(X_test_selected)
    
    X_test_pca_df = pd.DataFrame(X_test_pca, columns=pca_feature_names, index=X_test.index)
    reduced_test_data = pd.concat([X_test_pca_df, y_test], axis=1)
    reduced_test_data.to_csv('data/test_reduced.csv', index=False)
    
    # Save the feature reduction objects
    joblib.dump(final_features, 'models/selected_features.pkl')
    joblib.dump(pca, 'models/pca.pkl')
    joblib.dump(pca_feature_names, 'models/pca_feature_names.pkl')
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Feature Importance
    plt.subplot(2, 2, 1)
    top_10_features = feature_importance.head(10)
    plt.barh(range(len(top_10_features)), top_10_features['importance'])
    plt.yticks(range(len(top_10_features)), top_10_features['feature'])
    plt.xlabel('Importance')
    plt.title('Top 10 Feature Importance (Random Forest)')
    plt.gca().invert_yaxis()
    
    # Plot 2: PCA Explained Variance
    plt.subplot(2, 2, 2)
    plt.plot(range(1, 11), explained_variance_ratio, 'bo-')
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('PCA Explained Variance')
    plt.grid(True)
    
    # Plot 3: Cumulative Explained Variance
    plt.subplot(2, 2, 3)
    plt.plot(range(1, 11), cumulative_variance, 'ro-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance')
    plt.grid(True)
    
    # Plot 4: Feature Selection Methods Comparison
    plt.subplot(2, 2, 4)
    method_counts = feature_counts.head(15)
    plt.bar(range(len(method_counts)), method_counts.values)
    plt.xticks(range(len(method_counts)), method_counts.index, rotation=45, ha='right')
    plt.ylabel('Selection Count')
    plt.title('Feature Selection Frequency')
    
    plt.tight_layout()
    plt.savefig('feature_reduction_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nFeature reduction completed!")
    print(f"Original features: {X_train.shape[1]}")
    print(f"Selected features: {len(final_features)}")
    print(f"Final PCA components: {X_pca.shape[1]}")
    print(f"Variance retained: {cumulative_variance[-1]:.4f}")

if __name__ == "__main__":
    perform_feature_reduction()