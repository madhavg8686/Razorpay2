"""
Model definitions for fraud detection.
"""

import logging
from typing import Dict, Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

logger = logging.getLogger(__name__)


class FraudDetectionModel:
    """Base class for fraud detection models."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize model.
        
        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.model = None
        self.model_type = config.get('model_type', 'random_forest')
    
    def build(self):
        """Build and return the model based on configuration."""
        if self.model_type == 'logistic_regression':
            self.model = self._build_logistic_regression()
        elif self.model_type == 'random_forest':
            self.model = self._build_random_forest()
        elif self.model_type == 'xgboost':
            self.model = self._build_xgboost()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"Built {self.model_type} model")
        return self.model
    
    def _build_logistic_regression(self):
        """Build logistic regression model."""
        class_weight = None
        if self.config.get('use_class_weights'):
            class_weight = self.config.get('class_weight_strategy', 'balanced')
        
        return LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=self.config.get('random_state', 42),
            n_jobs=-1
        )
    
    def _build_random_forest(self):
        """Build random forest model."""
        class_weight = None
        if self.config.get('use_class_weights'):
            class_weight = self.config.get('class_weight_strategy', 'balanced')
        
        return RandomForestClassifier(
            n_estimators=self.config.get('n_estimators', 100),
            max_depth=self.config.get('max_depth', 15),
            min_samples_split=self.config.get('min_samples_split', 20),
            min_samples_leaf=self.config.get('min_samples_leaf', 10),
            random_state=self.config.get('random_state', 42),
            n_jobs=-1,
            class_weight=class_weight,
            verbose=1
        )
    
    def _build_xgboost(self):
        """Build XGBoost model."""
        # Calculate scale_pos_weight to handle class imbalance
        scale_pos_weight = 1.0
        if self.config.get('use_class_weights'):
            # Assuming class imbalance favors negative class
            scale_pos_weight = 19  # Assuming ~5% fraud rate
        
        return xgb.XGBClassifier(
            max_depth=self.config.get('xgb_max_depth', 7),
            learning_rate=self.config.get('xgb_learning_rate', 0.1),
            n_estimators=self.config.get('xgb_n_estimators', 100),
            subsample=self.config.get('xgb_subsample', 0.8),
            scale_pos_weight=scale_pos_weight,
            random_state=self.config.get('random_state', 42),
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=1
        )
    
    def train(self, X_train, y_train):
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        if self.model is None:
            self.build()
        
        logger.info(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        logger.info("Model training completed")
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Features to predict
        
        Returns:
            Predicted class labels (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Features to predict
        
        Returns:
            Probability predictions (n_samples, 2)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, feature_names=None):
        """
        Get feature importance scores.
        
        Args:
            feature_names: List of feature names
        
        Returns:
            DataFrame with feature importance
        """
        import pandas as pd
        
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if self.model_type == 'logistic_regression':
            importances = np.abs(self.model.coef_[0])
            feature_names = feature_names or [f"Feature_{i}" for i in range(len(importances))]
        elif self.model_type in ['random_forest', 'xgboost']:
            importances = self.model.feature_importances_
            feature_names = feature_names or [f"Feature_{i}" for i in range(len(importances))]
        else:
            return None
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_model(self):
        """Get the underlying model object."""
        return self.model


class EnsembleModel:
    """Ensemble of fraud detection models for robust predictions."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ensemble model.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.models = []
    
    def add_model(self, model):
        """Add a model to the ensemble."""
        self.models.append(model)
    
    def train(self, X_train, y_train):
        """Train all models in ensemble."""
        for i, model in enumerate(self.models):
            logger.info(f"Training model {i+1}/{len(self.models)}")
            model.train(X_train, y_train)
    
    def predict_proba(self, X):
        """
        Get ensemble probability predictions (average).
        
        Args:
            X: Features to predict
        
        Returns:
            Average probability predictions
        """
        predictions = np.zeros((len(X), 2))
        
        for model in self.models:
            predictions += model.predict_proba(X)
        
        predictions /= len(self.models)
        return predictions
    
    def predict(self, X, threshold=0.5):
        """
        Get ensemble predictions with custom threshold.
        
        Args:
            X: Features to predict
            threshold: Decision threshold for fraud
        
        Returns:
            Binary predictions
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
