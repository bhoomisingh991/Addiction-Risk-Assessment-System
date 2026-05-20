# model_train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_and_save(data_path, target_col, categorical_features, numeric_features, condition_name):
    """
    Train multiple models and save the best one
    """
    print(f"\n{'='*60}")
    print(f"Training {condition_name.upper()} Model")
    print(f"{'='*60}")
    
    # Load data
    df = pd.read_csv(data_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True)}")
    
    # Create preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Save test data
    X_test.to_csv(f"{condition_name}_X_test.csv", index=False)
    y_test.to_csv(f"{condition_name}_y_test.csv", index=False)
    
    # Models to try
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(probability=True, kernel='rbf', random_state=42)
    }
    
    best_model = None
    best_score = 0
    best_name = ""
    results = {}
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {'accuracy': acc, 'auc': auc}
        print(f"{name:20} | Accuracy: {acc:.4f} | AUC: {auc:.4f}")
        
        if acc > best_score:
            best_score = acc
            best_model = pipeline
            best_name = name
    
    print(f"\n🏆 Best model: {best_name} (Accuracy: {best_score:.4f})")
    
    # Cross-validation
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Save model
    joblib.dump(best_model, f"{condition_name}_best_model.pkl")
    print(f"✓ Saved {condition_name}_best_model.pkl")
    
    # Save feature names
    joblib.dump(list(X.columns), f"{condition_name}_features.pkl")
    
    return best_model

# Alcohol Use Disorder
alcohol_cat = ['neglected_responsibilities', 'continued_use', 'tolerance', 'withdrawal', 'gender', 'family_history']
alcohol_num = ['drinking_frequency', 'drinks_per_occasion', 'binge_episodes', 'cravings', 'failed_attempts', 'time_spent', 'age']
train_and_save('alcohol_data.csv', 'alcohol_disorder', alcohol_cat, alcohol_num, 'alcohol')

# Nicotine Dependence
nicotine_cat = ['smoke_when_sick', 'gender']
nicotine_num = ['cigs_per_day', 'time_to_first', 'difficulty_refraining', 'hardest_cigarette', 'years_smoking', 'quit_attempts', 'age', 'stress_level']
train_and_save('nicotine_data.csv', 'nicotine_dependence', nicotine_cat, nicotine_num, 'nicotine')

# Screen Addiction
screen_cat = ['neglect_activities', 'sleep_disruption', 'preoccupation', 'escapism', 'withdrawal_symptoms', 'gender', 'employed']
screen_num = ['screen_time_hours', 'social_media_hours', 'gaming_hours', 'loss_of_control', 'reduction_attempts', 'age']
train_and_save('screen_addiction_data.csv', 'screen_addiction', screen_cat, screen_num, 'screen')

print("\n" + "="*60)
print("✅ All models trained and saved successfully!")
print("="*60)