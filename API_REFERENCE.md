# Module Documentation - Fraud Detection System

## src/config.py - Configuration Management

### Config Class
Loads and manages YAML configuration file.

**Methods:**
- `__init__(config_path)` - Initialize with config file
- `get(key, default)` - Get config value (supports nested keys like 'model.n_estimators')
- `__getitem__(key)` - Get config section dictionary

**Example:**
```python
config = Config('config.yaml')
model_type = config.get('model.model_type')  # 'random_forest'
model_config = config['model']  # Full model section
```

---

## src/data_loader.py - Data Loading & Generation

### DataLoader Class
Load or generate transaction data.

**Methods:**
- `load_or_generate()` - Load from file or generate synthetic data
- `generate_sample_data()` - Create synthetic transactions
- `load_raw_data()` - Load raw transaction data
- `load_processed_data()` - Load pre-engineered features
- `save_processed_data(df)` - Save processed data to CSV

**Synthetic Data Features:**
- transaction_id, timestamp, amount
- merchant_id, merchant_category
- customer_id, customer_age
- is_international, device_type
- is_fraud (labels)

**Example:**
```python
loader = DataLoader(config)
df = loader.load_or_generate()  # Generate or load data

# Split into train/test
train_df, test_df = split_data(df, test_size=0.2)
```

### split_data Function
Stratified train/test split preserving fraud distribution.

**Parameters:**
- `df` - Input DataFrame
- `test_size` - Test set fraction (default 0.2)
- `random_state` - Random seed (default 42)

**Returns:**
- `(train_df, test_df)` - Stratified split

---

## src/features.py - Feature Engineering

### FeatureEngineer Class
Engineer features from raw transaction data.

**Methods:**
- `engineer_features(df)` - Main feature engineering pipeline
- `get_feature_names()` - Get list of engineered features
- `encode_categorical_features(df)` - One-hot encode categories
- `scale_features(X_train, X_test, method)` - Scale features with train statistics

**Feature Categories:**

**Amount Features:**
- `amount` - Transaction amount
- `amount_log` - Log-transformed amount
- `amount_vs_merchant_mean` - Deviation from merchant average
- `is_high_amount` - High-amount anomaly flag

**Temporal Features:**
- `hour_of_day`, `day_of_week`, `day_of_month`, `month`
- `is_night` - Night transaction (22:00-06:00)
- `is_weekend` - Weekend transaction

**Geographic Features:**
- `is_international` - Cross-border transaction
- `international_high_amount` - International + high amount combination

**Merchant Features:**
- `merchant_fraud_risk` - Historical fraud rate
- `merchant_transaction_volume` - Transaction frequency

**Customer Features:**
- `customer_fraud_rate` - Historical fraud rate
- `customer_transaction_count` - Account activity
- `customer_avg_amount` - Average spending
- `customer_is_high_risk` - Risk flag (fraud_rate > 5%)
- `customer_velocity` - Log-transformed transaction count
- `customer_age_years` - Normalized customer age

**Example:**
```python
engineer = FeatureEngineer(config)
df_features = engineer.engineer_features(df)
df_features = FeatureEngineer.encode_categorical_features(df_features)

# Scale features
X_train_scaled, X_test_scaled, scaler = FeatureEngineer.scale_features(
    X_train, X_test, scaling_method='standard'
)
```

---

## src/models.py - Model Definitions

### FraudDetectionModel Class
Build and train fraud detection models.

**Constructor:**
```python
model = FraudDetectionModel(config_dict)
```

**Methods:**
- `build()` - Build model based on config
- `train(X_train, y_train)` - Train model
- `predict(X)` - Get binary predictions (0/1)
- `predict_proba(X)` - Get fraud probability scores
- `get_feature_importance(feature_names)` - Return feature importance DataFrame
- `get_model()` - Get underlying sklearn model

**Supported Models:**
1. `logistic_regression` - Fast, interpretable
2. `random_forest` - Balanced performance (default)
3. `xgboost` - Best accuracy, requires tuning

**Example:**
```python
model = FraudDetectionModel(config['model'])
model.build()
model.train(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# Feature importance
importance_df = model.get_feature_importance(feature_cols)
```

### EnsembleModel Class
Combine multiple models for robust predictions.

**Methods:**
- `add_model(model)` - Add model to ensemble
- `train(X_train, y_train)` - Train all models
- `predict_proba(X)` - Average ensemble probabilities
- `predict(X, threshold)` - Get binary predictions with custom threshold

---

## src/train.py - Training Pipeline

### FraudDetectionTrainer Class
Complete training pipeline from data to model.

**Constructor:**
```python
trainer = FraudDetectionTrainer(config_path='config.yaml')
```

**Methods:**
- `run()` - Execute full pipeline
  1. Load/generate data
  2. Engineer features
  3. Split data (stratified)
  4. Scale features
  5. Build and train model
  6. Evaluate on train/test
  7. Save artifacts

**Example:**
```python
trainer = FraudDetectionTrainer('config.yaml')
result = trainer.run()

# Access results
model = result['model']
X_test = result['X_test']
y_test = result['y_test']
y_pred = result['y_pred']
y_pred_proba = result['y_pred_proba']
```

**Output Files:**
- `models/fraud_detector.pkl` - Trained model
- `models/scaler.pkl` - Feature scaler
- `models/feature_names.pkl` - Feature names
- `logs/fraud_detection.log` - Execution log

---

## src/evaluate.py - Evaluation & Metrics

### ModelEvaluator Class
Evaluate model performance with comprehensive metrics.

**Constructor:**
```python
evaluator = ModelEvaluator('models/fraud_detector.pkl')
```

**Methods:**

**evaluate(X_test, y_test, threshold=0.5)**
Returns comprehensive metrics dictionary:
```python
{
    'accuracy': float,
    'precision': float,        # Minimize false positives
    'recall': float,           # Maximize fraud detection
    'f1_score': float,         # Balanced metric
    'roc_auc': float,          # Overall discrimination
    'specificity': float,      # True negative rate
    'sensitivity': float,      # True positive rate
    'threshold': float,
    'confusion_matrix': {
        'true_negatives': int,
        'false_positives': int,
        'false_negatives': int,
        'true_positives': int,
    },
    'financial_impact': {
        'false_positive_cost': float,
        'false_negative_cost': float,
        'total_cost': float,
    }
}
```

**analyze_threshold(y_test, y_pred_proba)**
Returns DataFrame with performance at different thresholds:
```
   threshold  precision  recall  f1_score  false_positives  false_negatives  total_cost
```

**plot_roc_curve(y_test, y_pred_proba, output_path)**
Generate ROC curve visualization.

**plot_precision_recall(y_test, y_pred_proba, output_path)**
Generate Precision-Recall curve visualization.

**plot_confusion_matrix(y_test, y_pred, output_path)**
Generate confusion matrix heatmap.

**save_results(metrics, output_path)**
Save metrics dictionary to JSON file.

**Example:**
```python
evaluator = ModelEvaluator('models/fraud_detector.pkl')

# Full evaluation
metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test, y_test, threshold=0.5)

# Threshold analysis
threshold_df = evaluator.analyze_threshold(y_test, y_pred_proba)

# Visualizations
evaluator.plot_roc_curve(y_test, y_pred_proba, 'results/roc.png')
evaluator.plot_precision_recall(y_test, y_pred_proba, 'results/pr.png')
evaluator.plot_confusion_matrix(y_test, y_pred, 'results/cm.png')

# Save results
evaluator.save_results(metrics, 'results/report.json')
```

---

## Configuration Reference (config.yaml)

### data section
```yaml
data:
  raw_data_path: "data/raw/transactions.csv"
  processed_data_path: "data/processed/features.csv"
  generate_sample_data: true      # Generate synthetic data
  n_samples: 10000                # Number of transactions
  fraud_rate: 0.05                # 5% fraud
  test_size: 0.2                  # 80/20 split
  random_state: 42                # Reproducibility
```

### features section
```yaml
features:
  use_amount_features: true       # Enable amount-based features
  use_temporal_features: true     # Enable time features
  use_geographic_features: true   # Enable location features
  use_merchant_features: true     # Enable merchant features
  use_customer_features: true     # Enable customer features
  scale_features: true            # Normalize features
  scaling_method: "standard"      # standard or minmax
  missing_strategy: "median"      # How to handle NaNs
```

### model section
```yaml
model:
  model_type: "random_forest"     # logistic_regression, random_forest, xgboost
  n_estimators: 100               # Number of trees
  max_depth: 15                   # Tree depth
  min_samples_split: 20           # Min samples to split
  min_samples_leaf: 10            # Min samples per leaf
  use_class_weights: true         # Handle imbalance
  class_weight_strategy: "balanced"
```

### evaluation section
```yaml
evaluation:
  metrics: [precision, recall, f1, roc_auc]
  decision_threshold: 0.5         # Fraud prediction threshold
  false_positive_cost: 2.0        # Cost of blocking legitimate
  false_negative_cost: 50.0       # Cost of missing fraud
  cv_folds: 5                     # Cross-validation folds
  show_feature_importance: true   # Print top features
  n_important_features: 15        # Number to show
```

### output section
```yaml
output:
  model_output_path: "models/fraud_detector.pkl"
  scaler_output_path: "models/scaler.pkl"
  results_path: "results/evaluation_report.json"
  log_file: "logs/fraud_detection.log"
  log_level: "INFO"
```

---

## Key Metrics Explained

**Precision** = TP / (TP + FP)
- Percentage of predicted fraud that is actually fraud
- High precision = Few false alarms (avoid blocking legitimate customers)

**Recall (Sensitivity)** = TP / (TP + FN)
- Percentage of actual fraud that is detected
- High recall = Catch most fraud (minimize missed fraud)

**F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)
- Harmonic mean of precision and recall
- Good balanced metric

**ROC-AUC** = Area under ROC curve
- Measures discrimination ability across all thresholds
- 0.5 = random, 1.0 = perfect

**Specificity** = TN / (TN + FP)
- True negative rate
- Percentage of legitimate transactions correctly identified

**Confusion Matrix:**
```
                Predicted Fraud  Predicted Legitimate
Actual Fraud    TP              FN (missed fraud)
Actual Legit    FP (false alarm) TN
```

---

## Best Practices

1. **Always use stratified split** for imbalanced fraud data
2. **Scale features** before training most models
3. **Use class weights** to handle imbalance
4. **Analyze confusion matrix** to understand trade-offs
5. **Consider financial costs** of FP vs FN
6. **Test multiple thresholds** to find optimal point
7. **Use cross-validation** for robust estimates
8. **Monitor feature importance** for interpretability
9. **Never use test set** for model development
10. **Document all changes** and metrics

---

## Version Info
- Fraud Detection System v1.0.0
- Developed for Razorpay AI Risk Manager Track 02
- Built with: pandas, scikit-learn, xgboost, matplotlib, seaborn
- Python 3.8+
