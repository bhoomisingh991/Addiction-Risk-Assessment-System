# model_test.py
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

def evaluate_condition(condition_name):
    """
    Evaluate a trained model on test data
    """
    try:
        # Load model and test data
        model = joblib.load(f"{condition_name}_best_model.pkl")
        X_test = pd.read_csv(f"{condition_name}_X_test.csv")
        y_test = pd.read_csv(f"{condition_name}_y_test.csv").squeeze()
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\n{'='*60}")
        print(f"{condition_name.upper()} MODEL EVALUATION")
        print(f"{'='*60}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))
        print(f"Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return accuracy, auc
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"Make sure you've trained the {condition_name} model first!")
        return None, None

if __name__ == "__main__":
    print("="*60)
    print("ADDICTION RISK ASSESSMENT - MODEL EVALUATION")
    print("="*60)
    
    results = {}
    for condition in ['alcohol', 'nicotine', 'screen']:
        acc, auc = evaluate_condition(condition)
        if acc:
            results[condition] = {'accuracy': acc, 'auc': auc}
    
    print(f"\n{'='*60}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*60}")
    for condition, metrics in results.items():
        print(f"{condition.capitalize():12} | Accuracy: {metrics['accuracy']:.4f} | AUC: {metrics['auc']:.4f}")