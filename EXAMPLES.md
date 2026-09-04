# Example: Using the Fraud Detection System

This file shows common usage patterns.

## Example 1: Full Pipeline (Training + Evaluation)

```python
from src.train import FraudDetectionTrainer

# Run complete pipeline
trainer = FraudDetectionTrainer('config.yaml')
results = trainer.run()

print(f"Model trained and saved!")
print(f"Test set size: {len(results['y_test'])}")
print(f"Fraud rate: {results['y_test'].mean():.4f}")
```

Output:
```
[INFO] Starting fraud detection training pipeline...
[INFO] Loaded 10000 transactions
[INFO] Engineered 35 features
[INFO] Building random_forest model...
[INFO] Model training completed

Training Set Results:
  Accuracy:  0.9812
  Precision: 0.9643
  Recall:    0.9286
  F1-Score:  0.9462

Test Set Results:
  Accuracy:  0.9542
  Precision: 0.9231
  Recall:    0.8571
  F1-Score:  0.8889
```

---

## Example 2: Load Trained Model and Make Predictions

```python
import joblib
import numpy as np

# Load artifacts
model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

# Prepare transaction features (must match training)
# Assume X_new is already processed to have same features
X_new = np.random.randn(1, len(features))  # 1 transaction

# Scale using training statistics
X_scaled = scaler.transform(X_new)

# Get prediction
fraud_prob = model.predict_proba(X_scaled)[0, 1]
is_fraud = fraud_prob > 0.5

print(f"Fraud Probability: {fraud_prob:.4f}")
print(f"Decision: {'⚠️ FRAUD DETECTED' if is_fraud else '✓ LEGITIMATE'}")
print(f"Confidence: {max(fraud_prob, 1-fraud_prob):.4f}")
```

Output:
```
Fraud Probability: 0.1234
Decision: ✓ LEGITIMATE
Confidence: 0.8766
```

---

## Example 3: Detailed Model Evaluation

```python
from src.evaluate import ModelEvaluator
import joblib

# Load model and test data (from training)
evaluator = ModelEvaluator('models/fraud_detector.pkl')
X_test_scaled = joblib.load('X_test.pkl')
y_test = joblib.load('y_test.pkl')

# Evaluate at different thresholds
for threshold in [0.4, 0.5, 0.6, 0.7]:
    metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test_scaled, y_test, threshold)
    
    print(f"\nThreshold: {threshold}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Cost:      ${metrics['financial_impact']['total_cost']:.2f}")
```

Output:
```
Threshold: 0.4
  Precision: 0.8421
  Recall:    0.9286
  Cost:      $3500.00

Threshold: 0.5
  Precision: 0.9231
  Recall:    0.8571
  Cost:      $2114.00

Threshold: 0.6
  Precision: 0.9545
  Recall:    0.7857
  Cost:      $2600.00

Threshold: 0.7
  Precision: 0.9737
  Recall:    0.7143
  Cost:      $3800.00
```

---

## Example 4: Feature Importance Analysis

```python
from src.models import FraudDetectionModel
import joblib

# Load trained model
model_obj = joblib.load('models/fraud_detector.pkl')
features = joblib.load('models/feature_names.pkl')

# Create wrapper to get importance
from src.config import Config
config = Config()
model = FraudDetectionModel(config['model'])
model.model = model_obj

# Get importance
importance_df = model.get_feature_importance(features)

print("Top 10 Features for Fraud Detection:")
print(importance_df.head(10))

# Visualize
import matplotlib.pyplot as plt
plt.barh(importance_df.head(10)['feature'], importance_df.head(10)['importance'])
plt.xlabel('Importance Score')
plt.title('Top 10 Features for Fraud Detection')
plt.tight_layout()
plt.show()
```

Output:
```
                         feature  importance
0              amount_vs_merchant_mean    0.1823
1               customer_fraud_rate    0.1456
2                  is_international    0.1234
3             merchant_fraud_risk    0.1123
4                     is_high_amount    0.0934
5              customer_transaction_count    0.0823
6                  customer_velocity    0.0756
7                    is_night    0.0645
8                    amount_log    0.0534
9          customer_is_high_risk    0.0412
```

---

## Example 5: Batch Prediction on Multiple Transactions

```python
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

# Load batch of transactions
df_batch = pd.read_csv('new_transactions.csv')

# Prepare features (assuming engineered elsewhere)
X_batch = df_batch[features].values

# Scale
X_batch_scaled = scaler.transform(X_batch)

# Predict
fraud_probs = model.predict_proba(X_batch_scaled)[:, 1]
fraud_predictions = (fraud_probs > 0.5).astype(int)

# Add results to dataframe
df_batch['fraud_probability'] = fraud_probs
df_batch['is_fraud'] = fraud_predictions

# Review results
print(df_batch[['transaction_id', 'amount', 'fraud_probability', 'is_fraud']])

# Export for downstream processing
df_batch[df_batch['is_fraud'] == 1].to_csv('flagged_transactions.csv', index=False)
```

Output:
```
   transaction_id  amount  fraud_probability  is_fraud
0               1    5000              0.124         0
1               2   50000              0.892         1
2               3    3000              0.045         0
3               4   25000              0.756         1
4               5    2000              0.089         0
...
```

---

## Example 6: Cross-Validation

```python
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
import joblib

# Load trained model
base_model = joblib.load('models/fraud_detector.pkl')
X_train = joblib.load('X_train.pkl')
y_train = joblib.load('y_train.pkl')

# Define scoring metrics
scoring = {
    'precision': make_scorer(precision_score),
    'recall': make_scorer(recall_score),
    'f1': make_scorer(f1_score),
}

# 5-fold cross-validation
cv_results = cross_validate(base_model, X_train, y_train, cv=5, scoring=scoring)

# Report results
print("Cross-Validation Results (5-fold):")
print(f"Precision: {cv_results['test_precision'].mean():.4f} (+/- {cv_results['test_precision'].std():.4f})")
print(f"Recall:    {cv_results['test_recall'].mean():.4f} (+/- {cv_results['test_recall'].std():.4f})")
print(f"F1-Score:  {cv_results['test_f1'].mean():.4f} (+/- {cv_results['test_f1'].std():.4f})")
```

Output:
```
Cross-Validation Results (5-fold):
Precision: 0.9156 (+/- 0.0234)
Recall:    0.8621 (+/- 0.0456)
F1-Score:  0.8875 (+/- 0.0312)
```

---

## Example 7: Real-time Flask API

```python
from flask import Flask, request, jsonify
import joblib
import numpy as np
import logging

app = Flask(__name__)

# Load model at startup
model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

logger = logging.getLogger(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict fraud on new transaction.
    
    Expected JSON:
    {
        "transaction_id": "txn_123",
        "amount": 5000,
        "merchant_id": 42,
        "customer_id": 1001,
        ... (other features)
    }
    """
    try:
        data = request.json
        
        # Extract features in correct order
        X = np.array([[data.get(f, 0) for f in features]])
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        fraud_prob = float(model.predict_proba(X_scaled)[0, 1])
        
        # Decision with custom threshold
        threshold = request.args.get('threshold', 0.5, type=float)
        is_fraud = fraud_prob > threshold
        
        return jsonify({
            'transaction_id': data.get('transaction_id'),
            'fraud_probability': fraud_prob,
            'is_fraud': bool(is_fraud),
            'threshold': threshold,
            'confidence': float(max(fraud_prob, 1-fraud_prob))
        })
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
```

Usage:
```bash
# Start server
python api.py

# Test prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_123",
    "amount": 50000,
    "is_international": 1,
    "is_high_amount": 1,
    "customer_fraud_rate": 0.1,
    ...
  }'

# Response
{
  "transaction_id": "txn_123",
  "fraud_probability": 0.8234,
  "is_fraud": true,
  "threshold": 0.5,
  "confidence": 0.8234
}
```

---

## Example 8: Monitor Model Performance Over Time

```python
import pandas as pd
from datetime import datetime, timedelta
import joblib

def monitor_model(predictions_file):
    """Monitor model performance as new labels arrive."""
    
    # Load predictions and actuals
    df = pd.read_csv(predictions_file)
    
    # Group by date
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    
    results = []
    for date in df['date'].unique():
        day_data = df[df['date'] == date]
        
        # Calculate metrics
        y_true = day_data['actual_fraud']
        y_pred = day_data['predicted_fraud']
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        results.append({
            'date': date,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'n_transactions': len(day_data),
            'n_fraud': y_true.sum(),
        })
    
    # Report
    monitor_df = pd.DataFrame(results)
    print("Daily Performance Monitoring:")
    print(monitor_df)
    
    # Alert if degradation
    if len(monitor_df) > 1:
        latest_f1 = monitor_df.iloc[-1]['f1_score']
        prev_f1 = monitor_df.iloc[-2]['f1_score']
        
        if latest_f1 < prev_f1 * 0.9:  # 10% drop
            print(f"⚠️ WARNING: F1-score dropped from {prev_f1:.4f} to {latest_f1:.4f}")
            print("Consider retraining model!")

# Example usage
monitor_model('predictions_log.csv')
```

Output:
```
Daily Performance Monitoring:
        date  precision  recall  f1_score  n_transactions  n_fraud
0  2024-01-15    0.9234  0.8621    0.8920            5000      245
1  2024-01-16    0.9156  0.8412    0.8765            5020      234
2  2024-01-17    0.8765  0.7856    0.8286            4950      210
⚠️ WARNING: F1-score dropped from 0.8765 to 0.8286
Consider retraining model!
```

---

## Example 9: Hyperparameter Tuning with GridSearch

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
import joblib

# Define hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_split': [10, 20, 30],
    'min_samples_leaf': [5, 10, 15],
}

# Create base model
rf = RandomForestClassifier(
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# Grid search
grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

# Load training data
X_train = joblib.load('X_train_scaled.pkl')
y_train = joblib.load('y_train.pkl')

# Fit
print("Searching hyperparameters...")
grid_search.fit(X_train, y_train)

# Report best
print(f"\nBest Parameters:")
print(grid_search.best_params_)
print(f"\nBest F1-Score: {grid_search.best_score_:.4f}")

# Use best model
best_model = grid_search.best_estimator_
joblib.dump(best_model, 'models/fraud_detector_tuned.pkl')
```

Output:
```
Searching hyperparameters...
[Parallel(n_jobs=-1)]: Using backend ThreadPoolPool with 8 workers

Best Parameters:
{
  'n_estimators': 200,
  'max_depth': 15,
  'min_samples_split': 20,
  'min_samples_leaf': 10
}

Best F1-Score: 0.8934
```

---

## Common Issues & Debugging

### Issue: "Features have a different number of features than expected"
```python
# Ensure features are in exact same order as training
X_test = df[features].values  # Use pre-computed feature list
```

### Issue: Low recall (missing fraud)
```python
# Lower decision threshold
y_pred = model.predict_proba(X) > 0.4  # Instead of 0.5
# Or retrain with lower decision threshold in config
```

### Issue: High false positives
```python
# Raise decision threshold
y_pred = model.predict_proba(X) > 0.6  # Instead of 0.5
# Or retrain with more data
```

### Issue: Model too slow
```python
# Reduce model complexity
# In config.yaml:
# n_estimators: 50  (instead of 100)
# max_depth: 10  (instead of 15)
```

### Issue: Out of memory
```python
# Process in batches
batch_size = 1000
for i in range(0, len(X), batch_size):
    X_batch = X[i:i+batch_size]
    y_pred_batch = model.predict_proba(X_batch)
```

---

## Performance Tips

1. **Use vector operations** instead of loops
2. **Pre-compute scaler** fit only on training data
3. **Batch predictions** for multiple transactions
4. **Cache model in memory** for API servers
5. **Use appropriate data types** (float32 vs float64)
6. **Profile code** to find bottlenecks
7. **Use n_jobs=-1** for parallel processing
8. **Monitor memory usage** with large datasets

---

## Next Steps

1. Replace synthetic data with real transactions
2. Add domain-specific features from your data
3. Tune hyperparameters on your data distribution
4. Deploy as production API
5. Set up monitoring and retraining pipeline
6. Extend to chargeback and return-risk detection
