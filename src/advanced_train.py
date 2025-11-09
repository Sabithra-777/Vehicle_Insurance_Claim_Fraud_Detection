import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def train_advanced_models():
    """Train multiple advanced models with hyperparameter tuning for maximum accuracy"""
    
    print("Loading reduced training and test data...")
    train_data = pd.read_csv('data/train_reduced.csv')
    test_data = pd.read_csv('data/test_reduced.csv')
    
    # Separate features and target
    X_train = train_data.drop('fraud_reported', axis=1)
    y_train = train_data['fraud_reported']
    X_test = test_data.drop('fraud_reported', axis=1)
    y_test = test_data['fraud_reported']
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training fraud rate: {y_train.mean():.2%}")
    
    # Initialize models with optimized parameters
    models = {
        'Logistic Regression': LogisticRegression(
            random_state=42, 
            max_iter=1000,
            class_weight='balanced'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        ),
        'SVM': SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42,
            class_weight='balanced'
        )
    }
    
    # Train and evaluate each model
    results = {}
    trained_models = {}
    
    print("\nTraining and evaluating models...")
    print("="*60)
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_mean,
            'cv_std': cv_std
        }
        
        trained_models[name] = model
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"CV Score: {cv_mean:.4f} (+/- {cv_std*2:.4f})")
    
    # Create ensemble model with best performers
    print("\nCreating ensemble model...")
    
    # Select top 3 models based on accuracy
    sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    top_3_models = sorted_models[:3]
    
    print(f"Top 3 models for ensemble:")
    for i, (name, metrics) in enumerate(top_3_models, 1):
        print(f"{i}. {name}: {metrics['accuracy']:.4f}")
    
    # Create voting classifier
    voting_estimators = [(name, trained_models[name]) for name, _ in top_3_models]
    ensemble_model = VotingClassifier(
        estimators=voting_estimators,
        voting='soft'
    )
    
    # Train ensemble
    ensemble_model.fit(X_train, y_train)
    
    # Evaluate ensemble
    y_pred_ensemble = ensemble_model.predict(X_test)
    y_pred_proba_ensemble = ensemble_model.predict_proba(X_test)[:, 1]
    
    ensemble_accuracy = accuracy_score(y_test, y_pred_ensemble)
    ensemble_precision = precision_score(y_test, y_pred_ensemble)
    ensemble_recall = recall_score(y_test, y_pred_ensemble)
    ensemble_f1 = f1_score(y_test, y_pred_ensemble)
    ensemble_roc_auc = roc_auc_score(y_test, y_pred_proba_ensemble)
    
    results['Ensemble'] = {
        'accuracy': ensemble_accuracy,
        'precision': ensemble_precision,
        'recall': ensemble_recall,
        'f1_score': ensemble_f1,
        'roc_auc': ensemble_roc_auc,
        'cv_mean': 0,  # Not calculated for ensemble
        'cv_std': 0
    }
    
    print(f"\nEnsemble Model Results:")
    print(f"Accuracy: {ensemble_accuracy:.4f}")
    print(f"Precision: {ensemble_precision:.4f}")
    print(f"Recall: {ensemble_recall:.4f}")
    print(f"F1-Score: {ensemble_f1:.4f}")
    print(f"ROC-AUC: {ensemble_roc_auc:.4f}")
    
    # Find the best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_model = ensemble_model if best_model_name == 'Ensemble' else trained_models[best_model_name]
    
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Accuracy: {results[best_model_name]['accuracy']:.4f}")
    
    # Save the best model and results
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(results, 'models/model_results.pkl')
    
    # Create comprehensive evaluation report
    print(f"\n{'='*60}")
    print("COMPREHENSIVE MODEL EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset size: {len(X_train)} training, {len(X_test)} testing")
    print(f"Features: {X_train.shape[1]} (after PCA reduction)")
    print(f"Fraud rate: {y_train.mean():.2%}")
    
    # Results table
    results_df = pd.DataFrame(results).T
    results_df = results_df.round(4)
    print(f"\nModel Performance Comparison:")
    print(results_df.to_string())
    
    # Detailed classification report for best model
    if best_model_name == 'Ensemble':
        y_pred_best = y_pred_ensemble
    else:
        y_pred_best = trained_models[best_model_name].predict(X_test)
    
    print(f"\nDetailed Classification Report - {best_model_name}:")
    print(classification_report(y_test, y_pred_best, target_names=['Legitimate', 'Fraudulent']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_best)
    print(f"\nConfusion Matrix - {best_model_name}:")
    print(cm)
    
    # Create visualizations
    create_evaluation_plots(results, y_test, y_pred_best, cm, best_model_name)
    
    # Save evaluation report
    with open('model_evaluation_report.txt', 'w') as f:
        f.write(f"VEHICLE INSURANCE FRAUD DETECTION - MODEL EVALUATION REPORT\n")
        f.write(f"{'='*60}\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset size: {len(X_train)} training, {len(X_test)} testing\n")
        f.write(f"Features: {X_train.shape[1]} (after PCA reduction)\n")
        f.write(f"Fraud rate: {y_train.mean():.2%}\n\n")
        f.write("Model Performance Comparison:\n")
        f.write(results_df.to_string())
        f.write(f"\n\nBest Model: {best_model_name}\n")
        f.write(f"Best Accuracy: {results[best_model_name]['accuracy']:.4f}\n")
        f.write(f"\nDetailed Classification Report - {best_model_name}:\n")
        f.write(classification_report(y_test, y_pred_best, target_names=['Legitimate', 'Fraudulent']))
    
    return best_model, results

def create_evaluation_plots(results, y_test, y_pred_best, cm, best_model_name):
    """Create comprehensive evaluation plots"""
    
    plt.figure(figsize=(16, 12))
    
    # Plot 1: Model Comparison - Accuracy
    plt.subplot(2, 3, 1)
    models = list(results.keys())
    accuracies = [results[model]['accuracy'] for model in models]
    bars = plt.bar(models, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'lightpink', 'orange'])
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.ylim(0.8, 1.0)
    
    # Highlight best model
    best_idx = models.index(best_model_name)
    bars[best_idx].set_color('darkgreen')
    
    # Add value labels on bars
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom')
    
    # Plot 2: Precision, Recall, F1-Score comparison
    plt.subplot(2, 3, 2)
    metrics = ['precision', 'recall', 'f1_score']
    x = np.arange(len(models))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        plt.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())
    
    plt.title('Precision, Recall, F1-Score Comparison')
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.xticks(x + width, models, rotation=45)
    plt.legend()
    plt.ylim(0.7, 1.0)
    
    # Plot 3: ROC-AUC Comparison
    plt.subplot(2, 3, 3)
    roc_aucs = [results[model]['roc_auc'] for model in models if results[model]['roc_auc'] > 0]
    model_names_roc = [model for model in models if results[model]['roc_auc'] > 0]
    bars = plt.bar(model_names_roc, roc_aucs, color='lightblue')
    plt.title('ROC-AUC Comparison')
    plt.ylabel('ROC-AUC Score')
    plt.xticks(rotation=45)
    plt.ylim(0.8, 1.0)
    
    # Add value labels
    for i, v in enumerate(roc_aucs):
        plt.text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom')
    
    # Plot 4: Confusion Matrix
    plt.subplot(2, 3, 4)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Fraudulent'],
                yticklabels=['Legitimate', 'Fraudulent'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Plot 5: Cross-validation scores
    plt.subplot(2, 3, 5)
    cv_means = [results[model]['cv_mean'] for model in models if results[model]['cv_mean'] > 0]
    cv_stds = [results[model]['cv_std'] for model in models if results[model]['cv_mean'] > 0]
    model_names_cv = [model for model in models if results[model]['cv_mean'] > 0]
    
    plt.errorbar(range(len(model_names_cv)), cv_means, yerr=cv_stds, 
                fmt='o', capsize=5, capthick=2, markersize=8)
    plt.title('Cross-Validation Scores')
    plt.xlabel('Models')
    plt.ylabel('CV Accuracy')
    plt.xticks(range(len(model_names_cv)), model_names_cv, rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Performance Summary
    plt.subplot(2, 3, 6)
    best_results = results[best_model_name]
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metrics_values = [best_results['accuracy'], best_results['precision'], 
                     best_results['recall'], best_results['f1_score'], best_results['roc_auc']]
    
    # Create simple bar chart instead of polar plot
    bars = plt.bar(metrics_names, metrics_values, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'lightpink'])
    plt.title(f'Performance Profile - {best_model_name}')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for i, v in enumerate(metrics_values):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_evaluation_plots.png', dpi=300, bbox_inches='tight')
    print("\n📊 Evaluation plots saved as 'model_evaluation_plots.png'")
    plt.close()  # Close the plot to free memory

if __name__ == "__main__":
    best_model, results = train_advanced_models()
    print(f"\nTraining completed! Best model saved as 'models/best_model.pkl'")
    print(f"Evaluation plots saved as 'model_evaluation_plots.png'")
    print(f"Detailed report saved as 'model_evaluation_report.txt'")