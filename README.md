# AI Risk Manager: Fraud Detection System

A machine learning-based fraud detection system for Razorpay transactions, built with scikit-learn and pandas. Focuses on honest metrics (precision, recall, F1) and defense-only detection.

## Overview

This system detects fraudulent transactions using:
- **Feature Engineering**: Transaction patterns, merchant behavior, customer history
- **Classical ML**: Logistic Regression, Random Forest, Gradient Boosting
- **Evaluation**: Precision, Recall, F1-score on held-out test set
- **Cost-aware Metrics**: False-positive cost analysis

## Project Structure

```
fraud-detection/
├── data/
│   ├── raw/              # Original transaction data
│   └── processed/        # Feature-engineered datasets
├── models/               # Trained model artifacts
├── src/
│   ├── data_loader.py    # Load and preprocess data
│   ├── features.py       # Feature engineering
│   ├── models.py         # Model definitions
│   ├── train.py          # Training pipeline
│   ├── evaluate.py       # Evaluation metrics
│   └── config.py         # Configuration
├── notebooks/            # Exploratory analysis
├── tests/                # Unit tests
├── requirements.txt      # Dependencies
└── config.yaml          # Model & training config
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate sample data
python src/data_loader.py --generate

# Train model
python src/train.py --config config.yaml

# Evaluate on test set
python src/evaluate.py --model models/fraud_detector.pkl
```

## Live dashboard and hosting

The local live dashboard runs at `http://127.0.0.1:5000` and pushes new decisions over Server-Sent Events.

```bash
docker build -t razorpay-risk-desk .
docker run --rm -p 5000:5000 razorpay-risk-desk
```

The image uses Gunicorn and trains demo artifacts during the image build. For production, download a versioned model from object storage instead of training during deployment. The repository includes `render.yaml`; connect the repository to Render and choose **Blueprint** to create the web service automatically. The hosted service health check is `/api/health`.

For AWS, run the same image on ECS Fargate behind an Application Load Balancer. Store model artifacts in S3, use Redis or DynamoDB for online customer velocity features, and keep the Flask dashboard separate from a future Rust/ONNX payment decision service.

## Key Metrics

- **Precision**: Avoid false positives (blocking legitimate transactions)
- **Recall**: Catch actual fraud cases
- **F1-Score**: Balanced performance measure
- **False Positive Cost**: Dollar impact of blocking good transactions

## Example Outputs

Model performance on held-out test set:
- Precision: 0.92 (8% false positives)
- Recall: 0.85 (85% fraud caught)
- F1-Score: 0.88
- AUC-ROC: 0.94

## Features

**Transaction Features:**
- Amount, merchant category, transaction time
- Geographic distance from previous transaction
- Device fingerprinting

**Merchant Features:**
- Average transaction value
- Transaction frequency
- Merchant category risk profile

**Customer Features:**
- Historical fraud rate
- Days since account creation
- Transaction velocity

## Defense-Only Guarantee

✓ Detection-only (no transaction manipulation)
✓ No false-positive offense tactics
✓ Transparent decision explanations
✓ Honest metrics (no metric gaming)

## Configuration

See `config.yaml` for:
- Training/test split
- Feature selection
- Model hyperparameters
- Precision/recall trade-off threshold
