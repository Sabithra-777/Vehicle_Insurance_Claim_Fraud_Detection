import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

def test_model():
    """
    Test the trained model on the reduced data.
    """
    # Load reduced data
    df = pd.read_csv('data/reduced_data.csv')
    X = df.drop('fraud_reported', axis=1)
    y = df['fraud_reported']

    # Load model
    model = joblib.load('best_model.pkl')

    # Predict
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    # Metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    roc_auc = roc_auc_score(y, y_proba)

    print("Model Evaluation on Full Dataset:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

if __name__ == "__main__":
    test_model()
