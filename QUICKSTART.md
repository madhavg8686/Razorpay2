# Quick Reference Guide - Fraud Detection System

## 1. Verify System Setup
```bash
python test_setup.py
```
Checks that all modules import correctly and configuration loads.

## 2. Train and Evaluate Model
```bash
python main.py
```
Complete pipeline: generate data → engineer features → train → evaluate.

**Output:** Model, metrics report, visualizations saved to `results/` and `models/`

## 3. Train with Custom Config
```bash
# Edit config.yaml to change parameters, then:
python main.py
```

Quick config tweaks:
- **Faster training**: Set `n_estimators: 50` and `max_depth: 8`
- **Better accuracy**: Set `model_type: xgboost`
- **Lower false positives**: Lower `decision_threshold` in eval section
- **Catch more fraud**: Raise `decision_threshold`

## 4. Use Trained Model for Predictions
```python
import joblib
import numpy as np

# Load artifacts
model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

# Prepare transaction features (must match training order)
X_new = np.array([[feature1, feature2, ..., featureN]])  # Shape: (1, n_features)

# Scale
X_scaled = scaler.transform(X_new)

# Predict
fraud_prob = model.predict_proba(X_scaled)[0, 1]
is_fraud = fraud_prob > 0.5

print(f"Fraud probability: {fraud_prob:.4f}")
print(f"Decision: {'FRAUD ⚠️' if is_fraud else 'LEGITIMATE ✓'}")
```

## 5. Analyze Model Performance
```python
from src.evaluate import ModelEvaluator
import joblib

# Load test data from training run
evaluator = ModelEvaluator('models/fraud_detector.pkl')

# Evaluate at different threshold
X_test_scaled = joblib.load('X_test_scaled.pkl')
y_test = joblib.load('y_test.pkl')

metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test_scaled, y_test, threshold=0.6)

# Find optimal threshold
threshold_analysis = evaluator.analyze_threshold(y_test, y_pred_proba)
print(threshold_analysis)
```

## 6. Generate Features from Raw Data
```python
import pandas as pd
from src.features import FeatureEngineer
from src.config import Config

# Load raw data
df = pd.read_csv('data/raw/transactions.csv')

# Engineer features
config = Config()
engineer = FeatureEngineer(config)
df_features = engineer.engineer_features(df)

# Encode categorical
df_features = FeatureEngineer.encode_categorical_features(df_features)

print(f"Engineered features: {df_features.shape[1]}")
```

## 7. Compare Models
```python
from src.models import FraudDetectionModel
from src.config import Config

config = Config()

models_to_test = ['logistic_regression', 'random_forest', 'xgboost']

for model_name in models_to_test:
    print(f"\nTraining {model_name}...")
    
    config_dict = config['model'].copy()
    config_dict['model_type'] = model_name
    
    model = FraudDetectionModel(config_dict)
    model.build()
    model.train(X_train_scaled, y_train)
    
    accuracy = model.model.score(X_test_scaled, y_test)
    print(f"  Accuracy: {accuracy:.4f}")
```

## 8. Feature Importance Analysis
```python
from src.models import FraudDetectionModel
import matplotlib.pyplot as plt

# After training
importance_df = model.get_feature_importance(feature_cols)

# Top 15 features
print(importance_df.head(15))

# Visualize
plt.figure(figsize=(10, 6))
plt.barh(importance_df.head(15)['feature'], importance_df.head(15)['importance'])
plt.xlabel('Importance')
plt.title('Top 15 Features for Fraud Detection')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()
```

## 9. Threshold Optimization
```python
from src.evaluate import ModelEvaluator

evaluator = ModelEvaluator('models/fraud_detector.pkl')

# Analyze performance across thresholds
threshold_df = evaluator.analyze_threshold(y_test, y_pred_proba)

# Find optimal by different metrics
print(f"Best F1 at threshold: {threshold_df.loc[threshold_df['f1_score'].idxmax(), 'threshold']}")
print(f"Best precision at threshold: {threshold_df.loc[threshold_df['precision'].idxmax(), 'threshold']}")

# Find lowest cost threshold
print(f"Lowest cost at threshold: {threshold_df.loc[threshold_df['total_cost'].idxmin(), 'threshold']}")
```

## 10. Visualize Results
```python
from src.evaluate import ModelEvaluator

evaluator = ModelEvaluator('models/fraud_detector.pkl')

# Generate all plots
evaluator.plot_roc_curve(y_test, y_pred_proba, 'results/roc.png')
evaluator.plot_precision_recall(y_test, y_pred_proba, 'results/pr.png')
evaluator.plot_confusion_matrix(y_test, y_pred, 'results/cm.png')

print("Plots saved to results/")
```

## 11. Work with Real Data

Replace synthetic data with actual Razorpay transactions:

1. Export transactions to CSV: `data/raw/transactions.csv`
2. Required columns: `timestamp`, `amount`, `merchant_id`, `customer_id`, `is_fraud`, etc.
3. Update `config.yaml`:
   ```yaml
   data:
     generate_sample_data: false  # Use real data
     raw_data_path: "data/raw/transactions.csv"
   ```
4. Run: `python main.py`

## 12. Cross-Validation
```python
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

scoring = {
    'precision': make_scorer(precision_score),
    'recall': make_scorer(recall_score),
    'f1': make_scorer(f1_score),
}

cv_results = cross_validate(model.model, X_train_scaled, y_train, 
                           cv=5, scoring=scoring)

print(f"Precision: {cv_results['test_precision'].mean():.4f}")
print(f"Recall: {cv_results['test_recall'].mean():.4f}")
print(f"F1: {cv_results['test_f1'].mean():.4f}")
```

## 13. Hyperparameter Tuning
```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_split': [10, 20, 30],
}

rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)

grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

print(f"Best params: {grid_search.best_params_}")
print(f"Best F1-score: {grid_search.best_score_:.4f}")
```

## 14. Production Deployment (Flask API)
```python
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    X = np.array([[data[f] for f in features]])
    X_scaled = scaler.transform(X)
    
    fraud_prob = model.predict_proba(X_scaled)[0, 1]
    
    return jsonify({
        'fraud_probability': float(fraud_prob),
        'is_fraud': bool(fraud_prob > 0.5),
        'confidence': float(max(fraud_prob, 1-fraud_prob))
    })

if __name__ == '__main__':
    app.run(debug=True)
```

## Key Commands Summary

| Task | Command |
|------|---------|
| Verify setup | `python test_setup.py` |
| Full pipeline | `python main.py` |
| Install deps | `pip install -r requirements.txt` |
| Dev dependencies | `pip install -r requirements-dev.txt` |
| View config | `cat config.yaml` |
| View results | `cat results/evaluation_report.json` |
| View logs | `cat logs/fraud_detection.log` |

## Common Issues & Solutions

**ImportError:** `pip install -r requirements.txt`

**Model not found:** Run `python main.py` first to train model

**Low recall:** Decrease `decision_threshold` in config.yaml

**False positives:** Increase `decision_threshold`

**Slow training:** Reduce `n_estimators` or `max_depth` in config.yaml

**Memory error:** Reduce `n_samples` in config.yaml for initial runs
