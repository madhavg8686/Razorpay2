"""
Training pipeline for fraud detection model.
"""

import logging
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from config import Config
from data_loader import DataLoader, split_data
from features import FeatureEngineer
from models import FraudDetectionModel

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FraudDetectionTrainer:
    """Training pipeline for fraud detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.data_loader = DataLoader(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.model = None
        self.scaler = None
    
    def run(self):
        """Execute full training pipeline."""
        logger.info("Starting fraud detection training pipeline...")
        
        # Load data
        df = self.data_loader.load_or_generate()
        logger.info(f"Loaded {len(df)} transactions")
        
        # Engineer features
        df = self.feature_engineer.engineer_features(df)
        
        # Encode categorical features
        df = FeatureEngineer.encode_categorical_features(df)
        logger.info(f"Total features: {df.shape[1]}")
        
        # Split data
        train_df, test_df = split_data(
            df,
            test_size=self.config.get('data.test_size', 0.2),
            random_state=self.config.get('data.random_state', 42)
        )
        
        # Prepare features and labels
        feature_cols = [col for col in train_df.columns 
                       if col not in ['transaction_id', 'timestamp', 'is_fraud',
                                     'customer_id', 'merchant_id']]
        
        X_train = train_df[feature_cols].copy()
        y_train = train_df['is_fraud'].copy()
        
        X_test = test_df[feature_cols].copy()
        y_test = test_df['is_fraud'].copy()
        
        logger.info(f"Features for training: {feature_cols[:5]}... ({len(feature_cols)} total)")
        logger.info(f"X_train shape: {X_train.shape}, y_train distribution:\n{y_train.value_counts()}")
        
        # Scale features
        if self.config.get('features.scale_features'):
            scaling_method = self.config.get('features.scaling_method', 'standard')
            X_train_scaled, X_test_scaled, self.scaler = FeatureEngineer.scale_features(
                X_train, X_test, scaling_method
            )
            logger.info(f"Features scaled using {scaling_method} scaling")
        else:
            X_train_scaled = X_train.values
            X_test_scaled = X_test.values
        
        # Build and train model
        model_config = self.config['model']
        self.model = FraudDetectionModel(model_config)
        self.model.build()
        self.model.train(X_train_scaled, y_train)
        
        # Get predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_proba_train = self.model.predict_proba(X_train_scaled)
        
        y_pred_test = self.model.predict(X_test_scaled)
        y_pred_proba_test = self.model.predict_proba(X_test_scaled)
        
        # Log results
        self._log_results(y_train, y_pred_train, "Training Set")
        self._log_results(y_test, y_pred_test, "Test Set")
        
        # Save model and scaler
        self._save_artifacts(feature_cols)
        
        # Feature importance
        self._print_feature_importance(feature_cols)
        
        logger.info("Training pipeline completed successfully!")
        
        return {
            'model': self.model,
            'scaler': self.scaler,
            'X_test': X_test_scaled,
            'y_test': y_test,
            'y_pred': y_pred_test,
            'y_pred_proba': y_pred_proba_test,
            'feature_names': feature_cols
        }
    
    def _log_results(self, y_true, y_pred, set_name):
        """Log evaluation results."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        )
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0
        
        logger.info(f"\n{set_name} Results:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f} (lower false positive cost)")
        logger.info(f"  Recall:    {recall:.4f} (catch more fraud)")
        logger.info(f"  F1-Score:  {f1:.4f}")
        logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
    
    def _save_artifacts(self, feature_cols):
        """Save trained model and scaler."""
        model_path = Path(self.config.get('output.model_output_path'))
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model.get_model(), model_path)
        logger.info(f"Model saved to {model_path}")
        
        if self.scaler:
            scaler_path = Path(self.config.get('output.scaler_output_path'))
            scaler_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.scaler, scaler_path)
            logger.info(f"Scaler saved to {scaler_path}")
        
        # Save feature names
        features_path = model_path.parent / "feature_names.pkl"
        joblib.dump(feature_cols, features_path)
        logger.info(f"Feature names saved to {features_path}")
    
    def _print_feature_importance(self, feature_cols):
        """Print top important features."""
        if not self.config.get('evaluation.show_feature_importance'):
            return
        
        importance_df = self.model.get_feature_importance(feature_cols)
        
        if importance_df is not None:
            n_features = self.config.get('evaluation.n_important_features', 15)
            logger.info(f"\nTop {n_features} Important Features:")
            logger.info(importance_df.head(n_features).to_string(index=False))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train fraud detection model')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    trainer = FraudDetectionTrainer(args.config)
    trainer.run()


if __name__ == '__main__':
    main()
