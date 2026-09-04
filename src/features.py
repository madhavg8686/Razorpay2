"""
Feature engineering for fraud detection.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Engineer features for fraud detection model."""
    
    def __init__(self, config):
        """Initialize feature engineer."""
        self.config = config
        self.feature_names: List[str] = []
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from raw transaction data."""
        df = df.copy()
        
        if df['timestamp'].dtype == 'object':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        logger.info("Engineering features...")
        
        if self.config.get('features.use_amount_features'):
            df = self._engineer_amount_features(df)
        
        if self.config.get('features.use_temporal_features'):
            df = self._engineer_temporal_features(df)
        
        if self.config.get('features.use_geographic_features'):
            df = self._engineer_geographic_features(df)
        
        if self.config.get('features.use_merchant_features'):
            df = self._engineer_merchant_features(df)
        
        if self.config.get('features.use_customer_features'):
            df = self._engineer_customer_features(df)
        
        df = self._handle_missing_values(df)
        
        logger.info(f"Engineered {len(self.feature_names)} features")
        return df
    
    def _engineer_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer amount-based features."""
        features = []
        df['amount_log'] = np.log1p(df['amount'])
        features.extend(['amount', 'amount_log'])
        
        merchant_amount_stats = df.groupby('merchant_id')['amount'].agg(['mean', 'std'])
        df['amount_vs_merchant_mean'] = df.apply(
            lambda row: (row['amount'] - merchant_amount_stats.loc[row['merchant_id'], 'mean']) / 
                       (merchant_amount_stats.loc[row['merchant_id'], 'std'] + 1),
            axis=1
        )
        features.append('amount_vs_merchant_mean')
        
        df['is_high_amount'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)
        features.append('is_high_amount')
        
        self.feature_names.extend(features)
        return df
    
    def _engineer_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer temporal features."""
        features = []
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        features.extend(['hour_of_day', 'day_of_week', 'day_of_month', 'month', 'is_night', 'is_weekend'])
        self.feature_names.extend(features)
        return df
    
    def _engineer_geographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer geographic features."""
        features = []
        df['is_international'] = df.get('is_international', 0).astype(int)
        df['international_high_amount'] = (
            (df['is_international'] == 1) & (df['amount'] > df['amount'].quantile(0.9))
        ).astype(int)
        features.extend(['is_international', 'international_high_amount'])
        self.feature_names.extend(features)
        return df
    
    def _engineer_merchant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer merchant-based features."""
        features = []
        
        merchant_stats = df.groupby('merchant_id').agg({
            'is_fraud': ['sum', 'mean', 'count'],
            'amount': ['mean', 'std'],
        }).fillna(0)
        
        merchant_stats.columns = ['fraud_count', 'fraud_rate', 'transaction_count', 'avg_amount', 'std_amount']
        merchant_stats = merchant_stats.reset_index()
        
        df = df.merge(merchant_stats[['merchant_id', 'fraud_rate', 'transaction_count']], 
                     on='merchant_id', how='left')
        
        df['merchant_fraud_risk'] = df['fraud_rate'].fillna(0)
        df['merchant_transaction_volume'] = np.log1p(df['transaction_count'].fillna(0))
        df = df.drop(columns=['fraud_rate', 'transaction_count'], errors='ignore')
        
        features.extend(['merchant_fraud_risk', 'merchant_transaction_volume'])
        self.feature_names.extend(features)
        return df
    
    def _engineer_customer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer customer-based features."""
        features = []
        
        # Use transform to avoid merge issues
        df['customer_fraud_rate'] = df.groupby('customer_id')['is_fraud'].transform('mean').fillna(0)
        df['customer_transaction_count'] = df.groupby('customer_id').cumcount() + 1
        df['customer_avg_amount'] = df.groupby('customer_id')['amount'].transform('mean').fillna(0)
        
        df['customer_is_high_risk'] = (df['customer_fraud_rate'] > 0.05).astype(int)
        df['customer_velocity'] = np.log1p(df['customer_transaction_count'])
        df['customer_age_years'] = df.get('customer_age', 30) / 10.0
        
        features.extend(['customer_fraud_rate', 'customer_transaction_count', 'customer_avg_amount', 
                        'customer_is_high_risk', 'customer_velocity', 'customer_age_years'])
        self.feature_names.extend(features)
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in features."""
        strategy = self.config.get('features.missing_strategy', 'median')
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if df[col].isnull().any():
                if strategy == 'median':
                    df[col].fillna(df[col].median(), inplace=True)
                elif strategy == 'mean':
                    df[col].fillna(df[col].mean(), inplace=True)
                else:
                    df[col].fillna(0, inplace=True)
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of engineered feature names."""
        return self.feature_names
    
    def get_categorical_features(self) -> List[str]:
        """Get categorical feature names for encoding."""
        return ['merchant_category', 'device_type']
    
    @staticmethod
    def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features."""
        categorical_features = ['merchant_category', 'device_type']
        for col in categorical_features:
            if col in df.columns:
                df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
        return df
    
    @staticmethod
    def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                      scaling_method: str = 'standard') -> Tuple[np.ndarray, np.ndarray, object]:
        """Scale features using train statistics."""
        if scaling_method == 'standard':
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
        else:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
