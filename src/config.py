"""
Configuration loader for fraud detection system.
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


class Config:
    """Load and manage configuration from YAML file."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path: Path to config.yaml file
        """
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found at {self.config_path}. Using defaults.")
            return self._get_defaults()
    
    def _get_defaults(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            'data': {
                'raw_data_path': 'data/raw/transactions.csv',
                'processed_data_path': 'data/processed/features.csv',
                'generate_sample_data': True,
                'n_samples': 10000,
                'fraud_rate': 0.05,
                'test_size': 0.2,
                'random_state': 42,
            },
            'features': {
                'use_amount_features': True,
                'use_temporal_features': True,
                'use_geographic_features': True,
                'use_merchant_features': True,
                'use_customer_features': True,
                'scale_features': True,
                'scaling_method': 'standard',
                'missing_strategy': 'median',
            },
            'model': {
                'model_type': 'random_forest',
                'n_estimators': 100,
                'max_depth': 15,
                'random_state': 42,
                'use_class_weights': True,
                'class_weight_strategy': 'balanced',
            },
            'evaluation': {
                'metrics': ['precision', 'recall', 'f1', 'roc_auc'],
                'decision_threshold': 0.5,
                'false_positive_cost': 2.0,
                'false_negative_cost': 50.0,
                'cv_folds': 5,
                'show_feature_importance': True,
            },
            'output': {
                'model_output_path': 'models/fraud_detector.pkl',
                'scaler_output_path': 'models/scaler.pkl',
                'results_path': 'results/evaluation_report.json',
                'log_file': 'logs/fraud_detection.log',
                'log_level': 'INFO',
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key (supports nested keys like 'model.n_estimators')."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def __getitem__(self, key: str) -> Dict[str, Any]:
        """Get configuration section."""
        return self.config.get(key, {})
