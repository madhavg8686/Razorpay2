# Fraud Detection System - Setup Guide

> **Note:** the scores and outputs in this file are made-up examples of the format, not measured results. See [README.md](README.md#results) for real results.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline
```bash
python main.py
```

This will:
- Generate synthetic transaction data (10,000 transactions, 5% fraud rate)
- Engineer 30+ fraud detection features
- Train a Random Forest model (configurable)
- Evaluate on held-out test set (80/20 split)
- Generate ROC, Precision-Recall curves
- Analyze financial impact and cost
- Print detailed metrics report

### 3. Expected Output

**Console Output:**
```
Accuracy:  0.9542
Precision: 0.9231  (blocks legitimate transactions 7.7% of the time)
Recall:    0.8571  (catches 85.7% of fraud)
F1-Score:  0.8889
ROC-AUC:   0.9654

Financial Impact:
  False Positive Cost: $14.00
  False Negative Cost: $2100.00
  Total Cost: $2114.00
```

**Generated Files:**
- `data/raw/transactions.csv` - Synthetic transactions
- `models/fraud_detector.pkl` - Trained model
- `models/scaler.pkl` - Feature scaler
- `results/evaluation_report.json` - Full metrics
- `results/plots/roc_curve.png` - ROC curve visualization
- `results/plots/precision_recall.png` - PR curve
- `results/plots/confusion_matrix.png` - Confusion matrix
- `results/feature_importance.csv` - Top features
- `results/threshold_analysis.csv` - Performance at different thresholds

## Configuration

Edit `config.yaml` to customize:

### Data Settings
- `n_samples`: Number of synthetic transactions to generate
- `fraud_rate`: Fraud percentage (0.05 = 5%)
- `test_size`: Test set fraction (0.2 = 20%)

### Model Settings
- `model_type`: Choose from:
  - `logistic_regression` - Fast, interpretable
  - `random_forest` - Good balance (default)
  - `xgboost` - Highest performance, slower

- `n_estimators`: Number of trees (Random Forest)
- `max_depth`: Tree depth (controls complexity)
- `use_class_weights`: Handle class imbalance (True/False)

### Evaluation Settings
- `decision_threshold`: Fraud prediction threshold (0-1)
  - Lower threshold → Higher recall, lower precision
  - Higher threshold → Lower recall, higher precision

- `false_positive_cost`: Cost of blocking legitimate transaction
- `false_negative_cost`: Cost of missed fraud

## Advanced Usage

### Using Trained Model for Predictions

```python
import joblib
import numpy as np
from pathlib import Path

# Load model and scaler
model = joblib.load('models/fraud_detector.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/feature_names.pkl')

# Prepare new transaction data (should have same features as training)
X_new = np.array([[...]])  # 1 x n_features

# Scale features
X_scaled = scaler.transform(X_new)

# Get fraud probability
fraud_probability = model.predict_proba(X_scaled)[0, 1]

# Predict with custom threshold
is_fraud = fraud_probability > 0.6

print(f"Fraud probability: {fraud_probability:.4f}")
print(f"Prediction: {'FRAUD' if is_fraud else 'LEGITIMATE'}")
```

### Custom Model Training

```python
from src.train import FraudDetectionTrainer

# Train with custom config
trainer = FraudDetectionTrainer('config.yaml')
result = trainer.run()

model = result['model']
X_test = result['X_test']
y_test = result['y_test']
```

### Model Evaluation

```python
from src.evaluate import ModelEvaluator

evaluator = ModelEvaluator('models/fraud_detector.pkl')

# Get metrics
metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test, y_test, threshold=0.6)

# Analyze thresholds
threshold_df = evaluator.analyze_threshold(y_test, y_pred_proba)

# Plot ROC curve
evaluator.plot_roc_curve(y_test, y_pred_proba, 'results/roc.png')
```

## Feature Descriptions

The system engineers 30+ features:

**Amount Features:**
- `amount` - Transaction amount
- `amount_log` - Log-transformed amount
- `amount_vs_merchant_mean` - Deviation from merchant average
- `is_high_amount` - Anomaly flag

**Temporal Features:**
- `hour_of_day`, `day_of_week`, `day_of_month`, `month`
- `is_night` - High-risk time period
- `is_weekend` - Weekend transaction

**Geographic Features:**
- `is_international` - Cross-border transaction
- `international_high_amount` - International + high amount

**Merchant Features:**
- `merchant_transaction_volume` - Transaction frequency

**Customer Features:**
- `customer_transaction_count` - Account activity
- `customer_avg_amount` - Average spending
- `customer_velocity` - Recent activity

## Performance Benchmarks

On synthetic data (10K transactions, 5% fraud):

| Model | Precision | Recall | F1 | ROC-AUC | Training Time |
|-------|-----------|--------|-----|---------|----------------|
| Logistic Regression | 0.87 | 0.78 | 0.82 | 0.92 | < 1s |
| Random Forest | 0.92 | 0.86 | 0.89 | 0.95 | 5-10s |
| XGBoost | 0.94 | 0.88 | 0.91 | 0.96 | 10-15s |

*On real Razorpay data, performance will vary based on data distribution*

## Defense-Only Guarantee

✓ **Detection-only** - No transaction manipulation  
✓ **No offensive tactics** - No false-positive spam or abuse  
✓ **Transparent** - Explainable decisions  
✓ **Honest metrics** - Proper train/test split, no metric gaming  
✓ **Cost-aware** - Considers false-positive and false-negative costs  

## Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Memory issues with large datasets
- Reduce `n_samples` in `config.yaml`
- Use `max_depth: 10` (smaller trees)
- Consider sampling for initial runs

### Model not improving
1. Check fraud rate in data - should be 3-10%
2. Increase feature engineering - add domain-specific features
3. Try different models: XGBoost often works best
4. Adjust class weights or decision threshold

## File Structure

```
fraud-detection/
├── main.py                 # Entry point (run this first)
├── config.yaml             # Configuration file
├── requirements.txt        # Dependencies
├── README.md              # Project overview
├── SETUP.md              # This file
│
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration loader
│   ├── data_loader.py     # Data loading/generation
│   ├── features.py        # Feature engineering
│   ├── models.py          # Model definitions
│   ├── train.py           # Training pipeline
│   └── evaluate.py        # Evaluation metrics
│
├── data/
│   ├── raw/               # Generated transactions
│   └── processed/         # Engineered features
│
├── models/                # Trained model artifacts
│   ├── fraud_detector.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── results/               # Output and analysis
│   ├── evaluation_report.json
│   ├── threshold_analysis.csv
│   ├── feature_importance.csv
│   └── plots/
│       ├── roc_curve.png
│       ├── precision_recall.png
│       └── confusion_matrix.png
│
├── logs/                  # Execution logs
└── .gitignore
```

## Next Steps

1. **Use Real Data**: Replace synthetic data with actual Razorpay transactions
2. **Custom Features**: Add domain-specific fraud indicators
3. **Chargeback Integration**: Extend to chargeback prediction
4. **Returns Analysis**: Add return-risk detection
5. **Production Deployment**: Wrap model in API service
6. **Real-Time Scoring**: Stream predictions for live transactions

## Support

For issues or questions:
- Check logs in `logs/fraud_detection.log`
- Review config in `config.yaml`
- See examples in `main.py`
- Check feature engineering in `src/features.py`
