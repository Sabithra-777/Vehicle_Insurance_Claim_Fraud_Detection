# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings

warnings.filterwarnings("ignore")

def train_models(input_path='data/processed_data.csv'):
    df = pd.read_csv(input_path)
    
    # Separate features and target
    X = df.drop('fraud_reported', axis=1)
    y = df['fraud_reported']

    # Encode categorical features
    categorical_cols = X.select_dtypes(include='object').columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # Scale numerical features
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    # PCA for feature reduction
    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X)

    # Encode target as 0/1 for all models (needed for XGBoost)
    y_encoded = y.map({'N':0, 'Y':1})

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_pca, y_encoded, test_size=0.2, random_state=42)

    # Models and hyperparameter grids
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000),
        'RandomForest': RandomForestClassifier(),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }

    param_grids = {
        'LogisticRegression': {'C': [0.1, 1, 10]},
        'RandomForest': {'n_estimators': [100, 200], 'max_depth': [10, 20]},
        'XGBoost': {'n_estimators': [100, 200], 'max_depth': [3, 6], 'learning_rate': [0.1, 0.2]}
    }

    best_model = None
    best_score = 0
    best_name = ''

    for name, model in models.items():
        print(f"Training {name}...")
        grid = GridSearchCV(model, param_grids[name], cv=3, scoring='accuracy')
        grid.fit(X_train, y_train)
        y_pred = grid.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred)

        print(f"{name} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}\n")

        if accuracy > best_score:
            best_score = accuracy
            best_model = grid.best_estimator_
            best_name = name

    # Save best model and preprocessing objects
    joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(pca, 'pca.pkl')
    joblib.dump(X.columns.tolist(), 'pca_columns.pkl')  # original column order

    print(f"Best model: {best_name} with accuracy {best_score:.4f}")
    print("All model and preprocessing files saved successfully.")

if __name__ == "__main__":
    train_models()
