"""
Main script to run the complete fraud detection pipeline.

This script demonstrates the full workflow:
1. Generate or load transaction data
2. Engineer features
3. Train the model
4. Evaluate performance with metrics
5. Analyze results
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import Config
from data_loader import DataLoader, split_data
from features import FeatureEngineer
from models import FraudDetectionModel
from evaluate import ModelEvaluator
import joblib
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete fraud detection pipeline."""
    
    logger.info("=" * 80)
    logger.info("AI Risk Manager: Fraud Detection System")
    logger.info("=" * 80)
    
    # Load configuration
    config = Config("config.yaml")
    
    # Step 1: Load or generate data
    logger.info("\n[STEP 1] Loading/Generating Data")
    logger.info("-" * 80)
    data_loader = DataLoader(config)
    df = data_loader.load_or_generate()
    
    # Step 2: Engineer features
    logger.info("\n[STEP 2] Engineering Features")
    logger.info("-" * 80)
    feature_engineer = FeatureEngineer(config)
    df = feature_engineer.engineer_features(df)
    df = FeatureEngineer.encode_categorical_features(df)
    
    # Step 3: Split data
    logger.info("\n[STEP 3] Splitting Data")
    logger.info("-" * 80)
    train_df, test_df = split_data(
        df,
        test_size=config.get('data.test_size', 0.2),
        random_state=config.get('data.random_state', 42)
    )
    
    # Prepare features
    feature_cols = [col for col in train_df.columns 
                   if col not in ['transaction_id', 'timestamp', 'is_fraud',
                                 'customer_id', 'merchant_id']]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['is_fraud'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['is_fraud'].values
    
    logger.info(f"Feature count: {len(feature_cols)}")
    logger.info(f"Train/Test split: {len(X_train)}/{len(X_test)}")
    
    # Step 4: Scale features
    logger.info("\n[STEP 4] Scaling Features")
    logger.info("-" * 80)
    if config.get('features.scale_features'):
        scaling_method = config.get('features.scaling_method', 'standard')
        X_train_scaled, X_test_scaled, scaler = FeatureEngineer.scale_features(
            train_df[feature_cols], test_df[feature_cols], scaling_method
        )
        logger.info(f"Features scaled using {scaling_method} scaling")
        
        # Save scaler
        Path("models").mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, "models/scaler.pkl")
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
    
    # Step 5: Build and train model
    logger.info("\n[STEP 5] Building and Training Model")
    logger.info("-" * 80)
    model_config = config['model']
    model = FraudDetectionModel(model_config)
    model.build()
    model.train(X_train_scaled, y_train)
    
    # Save model
    model_path = Path("models/fraud_detector.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.get_model(), model_path)
    joblib.dump(feature_cols, model_path.parent / "feature_names.pkl")
    logger.info(f"Model saved to {model_path}")
    
    # Step 6: Evaluate on test set
    logger.info("\n[STEP 6] Evaluating Model on Test Set")
    logger.info("-" * 80)
    evaluator = ModelEvaluator(str(model_path))
    
    threshold = config.get('evaluation.decision_threshold', 0.5)
    metrics, y_pred, y_pred_proba = evaluator.evaluate(X_test_scaled, y_test, threshold)
    
    # Step 7: Threshold analysis
    logger.info("\n[STEP 7] Analyzing Different Thresholds")
    logger.info("-" * 80)
    threshold_df = evaluator.analyze_threshold(y_test, y_pred_proba)
    
    # Step 8: Generate visualizations
    logger.info("\n[STEP 8] Generating Visualizations")
    logger.info("-" * 80)
    results_dir = Path("results/plots")
    
    evaluator.plot_roc_curve(y_test, y_pred_proba, str(results_dir / "roc_curve.png"))
    evaluator.plot_precision_recall(y_test, y_pred_proba, str(results_dir / "precision_recall.png"))
    evaluator.plot_confusion_matrix(y_test, y_pred, str(results_dir / "confusion_matrix.png"))
    
    # Step 9: Save results
    logger.info("\n[STEP 9] Saving Results")
    logger.info("-" * 80)
    evaluator.save_results(metrics, "results/evaluation_report.json")
    threshold_df.to_csv("results/threshold_analysis.csv", index=False)
    
    # Step 10: Feature importance
    logger.info("\n[STEP 10] Feature Importance")
    logger.info("-" * 80)
    importance_df = model.get_feature_importance(feature_cols)
    if importance_df is not None:
        n_features = config.get('evaluation.n_important_features', 15)
        logger.info(f"\nTop {n_features} Important Features:")
        logger.info(importance_df.head(n_features).to_string(index=False))
        importance_df.to_csv("results/feature_importance.csv", index=False)
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY - Fraud Detection Model Performance")
    logger.info("=" * 80)
    logger.info(f"Model Type:     {config.get('model.model_type')}")
    logger.info(f"Precision:      {metrics['precision']:.4f} (blocks {metrics['precision']*100:.1f}% real fraud correctly)")
    logger.info(f"Recall:         {metrics['recall']:.4f} (catches {metrics['recall']*100:.1f}% of all fraud)")
    logger.info(f"F1-Score:       {metrics['f1_score']:.4f}")
    logger.info(f"ROC-AUC:        {metrics['roc_auc']:.4f}")
    logger.info(f"\nFinancial Impact (at threshold {threshold}):")
    logger.info(f"  False Positives: {metrics['confusion_matrix']['false_positives']} "
               f"(${metrics['financial_impact']['false_positive_cost']:.2f} cost)")
    logger.info(f"  False Negatives: {metrics['confusion_matrix']['false_negatives']} "
               f"(${metrics['financial_impact']['false_negative_cost']:.2f} cost)")
    logger.info(f"  Total Cost:      ${metrics['financial_impact']['total_cost']:.2f}")
    logger.info("\n✓ Defense-only model - no offensive tactics")
    logger.info("✓ Honest metrics on held-out test set")
    logger.info("✓ Cost-aware evaluation")
    logger.info("=" * 80)
    
    return model, evaluator, metrics


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
