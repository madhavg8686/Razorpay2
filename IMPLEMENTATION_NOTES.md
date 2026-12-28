# Implementation Notes - Fraud Detection System

> **Note:** the scores and outputs in this file are made-up examples of the format, not measured results. See [README.md](README.md#results) for real results.

## Design Decisions & Rationale

### 1. Feature Engineering Strategy

#### Amount Features
- **amount_log**: Fraud amounts often follow different distribution than legitimate
- **amount_vs_merchant_mean**: Outliers relative to merchant's typical transactions
- **is_high_amount**: Binary flag for extreme amounts (>95th percentile)

**Domain Insight:** Fraudsters tend to test with small amounts first, then jump to large amounts. Merchants have characteristic transaction patterns.

#### Temporal Features
- **hour_of_day, day_of_week**: Fraud peaks differ by time
- **is_night**: High-risk period (22:00-06:00) - legitimate txns less common
- **is_weekend**: Different customer behavior patterns

**Domain Insight:** Legitimate customers tend to shop during normal business hours. Fraud spikes late night and early morning.

#### Geographic Features
- **is_international**: Major risk factor - higher fraud rate
- **international_high_amount**: Combination flag - rare and risky

**Domain Insight:** International transactions are inherently riskier, especially when combined with high amounts.

#### Merchant Features
- **merchant_transaction_volume**: Activity level

**Domain Insight:** Some merchant categories (online retail) have higher fraud rates. High-volume merchants may attract more fraud.

#### Customer Features
- **customer_velocity**: Number of recent transactions

**Domain Insight:** Customers with fraud history are higher risk. Sudden velocity increase can indicate account takeover.

### 2. Model Selection

#### Logistic Regression
- **Pros**: Fast, interpretable coefficients, production-ready
- **Cons**: Assumes linear decision boundaries
- **Use when**: Need explanations, real-time latency critical, baseline needed

#### Random Forest (Default)
- **Pros**: Handles non-linearity, feature interactions, robust to outliers, good balance of speed/accuracy
- **Cons**: Less interpretable, moderate training time
- **Use when**: Need good accuracy without extensive tuning, reasonable latency acceptable

#### XGBoost
- **Pros**: State-of-the-art performance, handles imbalanced data well
- **Cons**: Slower training, requires hyperparameter tuning, can overfit
- **Use when**: Have computational resources, need best possible accuracy, tuning time available

### 3. Class Imbalance Handling

**Problem:** Only 5% of transactions are fraudulent (1:19 ratio)

**Solution:** Use `class_weight='balanced'`
- Automatically penalizes minority class errors more
- Equivalent to down-sampling majority or up-sampling minority
- Prevents model from learning to predict "all legitimate"

**Alternative approaches (not used but possible):**
- SMOTE: Synthetic oversampling of minority class
- Cost-sensitive learning: Penalize FN more than FP
- Threshold adjustment: Optimize decision threshold

### 4. Train/Test Evaluation Strategy

#### Stratified Split
```python
train_test_split(df, stratify=df['is_fraud'])
```
- Ensures fraud rate preserved in both splits
- Critical for imbalanced classification
- Prevents train/test distribution mismatch

#### Held-Out Test Set
- Never touches training data
- Evaluates true generalization performance
- No metric gaming or overfitting via evaluation

#### Cross-Validation
- Optional 5-fold CV for robust estimates
- Provides confidence intervals on metrics
- Useful for hyperparameter selection

### 5. Evaluation Metrics

#### Why Multiple Metrics?

Single metric can be misleading:

| Metric | Problem |
|--------|---------|
| Accuracy | 95% "accuracy" with 95% class but predicting all legitimate |
| Precision Only | 100% by predicting only high-confidence cases |
| Recall Only | 100% by predicting everything as fraud |

**Solution:** Use confusion matrix + Precision + Recall + F1 + ROC-AUC

#### Financial Cost Analysis

```
Total Cost = FP × FP_cost + FN × FN_cost
```

Where:
- **FP_cost = $2**: Cost of blocking a legitimate customer (customer service, chargeback risk)
- **FN_cost = $50**: Cost of missed fraud (actual loss + chargeback fees + disputes)

**Insight:** Missing fraud is 25x more expensive than false alarm!

This drives threshold selection: slightly higher false-positive rate acceptable if catches more fraud.

### 6. Feature Scaling

#### Standard Scaling (Default)
```
X_scaled = (X - mean) / std
```
- Centers at 0, unit variance
- Preserves outliers (good for sparse features)
- Better for tree-based models after linear models

#### MinMax Scaling (Alternative)
```
X_scaled = (X - min) / (max - min)
```
- Bounds to [0, 1]
- Squashes outliers
- Better when outliers are measurement errors

**Choice:** Standard scaling for better fraud detection (outliers important in fraud)

### 7. Decision Threshold Optimization

#### Default Threshold = 0.5
Sklearn's `predict()` uses this, but not always optimal.

#### Threshold Trade-offs
- **Lower threshold (e.g., 0.3)**: More fraud caught, more false alarms
- **Higher threshold (e.g., 0.7)**: Fewer false alarms, more missed fraud

#### Finding Optimal Threshold
1. Calculate precision, recall, F1 at multiple thresholds
2. Find point maximizing F1-score
3. Or minimize total cost considering FP/FN costs
4. Trade off with business requirements

**Example:** If customer complaints (FP) hurt business more than fraud losses (FN), increase threshold.

### 8. Defense-Only Guarantee

**Why This Matters:**
- Detection can't be weaponized for offense
- No false-positive "spam" or abuse tactics
- Strictly identify fraud, not create it

**Implementation:**
- Only predict fraud risk, never block legitimate txns permanently
- No manipulation of scores for abuse
- Transparent decision rules
- Honest metric reporting (no cherry-picking metrics)

---

## Fraud Patterns Detected

### Pattern 1: Amount Anomalies
- Transaction significantly larger than customer's typical
- Deviation from merchant's average transaction value
- Very high amounts (>95th percentile)

### Pattern 2: Geographic Risk
- International transactions (inherently higher risk)
- International + high amount combination
- Unusual location patterns for customer

### Pattern 3: Temporal Risk
- Night-time transactions (22:00-06:00)
- Unusual time for customer's typical behavior
- Weekend spike

### Pattern 4: Velocity
- Too many transactions in short time period
- Sudden customer behavior change
- Multiple merchants in sequence

### Pattern 5: Merchant Risk
- High-risk merchant categories (online retail)
- Merchant with history of fraud incidents
- Merchants prone to chargebacks

### Pattern 6: Customer Risk
- Customer with previous fraud history
- New account (higher risk)
- Account behavior change

---

## Known Limitations & Future Work

### Current Limitations
1. **Synthetic Data**: Real performance on actual Razorpay data TBD
2. **No Real-time Features**: Can't use real-time signals (IP location, device fingerprint)
3. **No Network Effects**: Doesn't detect fraud rings or coordinated attacks
4. **Static Thresholds**: Doesn't adapt to fraud evolution over time
5. **No Explainability**: Random Forest lacks per-decision explanation

### Future Enhancements

#### 1. Network Analysis
```
- Detect fraud rings: Same customer, multiple merchants, or vice versa
- Social network analysis: Find suspicious clusters
- Graph-based anomaly detection
```

#### 2. Real-time Features
```
- IP geolocation + matching with customer profile
- Device fingerprinting + matching with customer devices
- Velocity features from streaming data
- Real-time merchant risk updates
```

#### 3. Chargeback Prediction
```
- Predict which transactions likely to have chargebacks
- Link to underlying fraud causes
- Merchant category risk profiles
```

#### 4. Return Risk Scoring
```
- Predict high-return-rate customers
- Return fraud (wardrobing) detection
- Category-specific return patterns
```

#### 5. Adaptive Thresholds
```
- Adjust threshold per merchant (high-risk vs low-risk)
- Adjust per customer (new vs established)
- Time-based adjustment (fraud trends change)
```

#### 6. Explainability
```
- SHAP values for per-transaction explanations
- Feature contribution analysis
- Decision rule extraction from tree model
```

#### 7. Ensemble Methods
```
- Combine fraud detector with chargeback model
- Combine with return-risk model
- Meta-learner on top of multiple models
```

#### 8. Active Learning
```
- Identify uncertain cases for human review
- Use feedback to improve model
- Reduce labeling requirements
```

---

## Performance Expectations

### Synthetic Data (Current)
- Precision: ~0.92
- Recall: ~0.86
- F1: ~0.89
- ROC-AUC: ~0.95

### Real-World Factors
- Distribution shift (test data different from training)
- Label noise (manual labeling errors)
- Fraudsters adapt to detection
- Data quality issues

**Typical Real-World Performance:**
- Precision: 0.75-0.85
- Recall: 0.70-0.80
- F1: 0.72-0.82
- ROC-AUC: 0.88-0.93

---

## Deployment Considerations

### Real-Time Scoring
```
- Latency requirement: <100ms per transaction
- Throughput: millions of transactions per day
- Model size: ~50MB (manageable)
- Prediction time: ~1-5ms per transaction
```

### Model Monitoring
```
- Track precision/recall over time (degradation detection)
- Monitor feature distributions (data drift)
- Alert on performance drop
- Schedule retraining (monthly/quarterly)
```

### Feedback Loop
```
- Use manual reviews to improve labels
- Incorporate ground truth as data arrives
- Retrain periodically with new fraud patterns
- A/B test new model versions
```

### Integration Points
```
- Payment gateway: Pre-authorization check
- Risk systems: Supplement existing rules
- Dispute team: Flag for review
- Analytics: Track fraud evolution
```

---

## References & Research

### Key Papers
- "Machine Learning Methods for Detecting Fraud: Challenges and Opportunities" - Lernen Group
- "A Survey on Fraud Detection for Mobile Edge Computing" - IEEE
- "Class Imbalance Problem: Techniques and Applications" - IJCAI

### Industry Resources
- Kaggle Fraud Detection Competitions
- Rabobank's Fraud ML approach
- PayPal's Risk Management system
- Square's Fraud Prevention

### Metrics & Cost Analysis
- Cost-sensitive Learning literature
- Threshold optimization techniques
- Receiver Operating Characteristic analysis
- Precision-Recall trade-offs

---

## Reproducibility

All experiments fully reproducible:
- Fixed random seeds (random_state=42)
- Stratified splits
- Version-pinned dependencies (requirements.txt)
- Configuration in YAML (config.yaml)
- Results saved with timestamps

To reproduce:
```bash
pip install -r requirements.txt
python main.py
```

Results will be identical across runs on same hardware.

---

## Glossary

**TP (True Positive)**: Correctly detected fraud
**FP (False Positive)**: Legitimate transaction flagged as fraud
**TN (True Negative)**: Correctly identified legitimate transaction
**FN (False Negative)**: Missed fraud
**Precision**: Trustworthiness of fraud alerts (minimize false alarms)
**Recall**: Fraud coverage (catch as much fraud as possible)
**ROC-AUC**: Overall discrimination ability across thresholds
**F1-Score**: Balanced harmonic mean of precision and recall
**Class Imbalance**: Unequal distribution of classes (5% fraud, 95% legitimate)
**Class Weights**: Penalization scheme to handle imbalance
**Stratified Split**: Train/test split preserving class distribution
**Decision Threshold**: Probability cutoff for fraud prediction
**Financial Cost**: Monetary impact of prediction errors
