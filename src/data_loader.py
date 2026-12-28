"""
Data loading and generation for fraud detection.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and generate transaction data for fraud detection."""
    
    def __init__(self, config):
        """
        Initialize data loader.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.raw_data_path = Path(config.get('data.raw_data_path'))
        self.processed_data_path = Path(config.get('data.processed_data_path'))
    
    def load_or_generate(self) -> pd.DataFrame:
        """
        Load data from file or generate sample data.
        
        Returns:
            DataFrame with raw transaction data
        """
        # Check if raw data exists
        if self.raw_data_path.exists():
            logger.info(f"Loading data from {self.raw_data_path}")
            return pd.read_csv(self.raw_data_path)
        
        # Generate sample data
        if self.config.get('data.generate_sample_data'):
            logger.info("Generating sample transaction data...")
            return self.generate_sample_data()
        
        raise FileNotFoundError(f"Data file not found at {self.raw_data_path}")
    
    def generate_sample_data(self) -> pd.DataFrame:
        """
        Generate synthetic transaction data for testing.
        
        Returns:
            DataFrame with synthetic transactions
        """
        np.random.seed(self.config.get('data.random_state'))
        
        n_samples = self.config.get('data.n_samples', 10000)
        fraud_rate = self.config.get('data.fraud_rate', 0.05)
        
        # Fixed end date and random times of day, so results do not depend on when this runs
        end_date = datetime(2026, 9, 1)
        
        # Generate base data
        data = {
            'transaction_id': range(n_samples),
            'timestamp': [end_date - timedelta(days=int(np.random.randint(0, 365)), seconds=int(np.random.randint(0, 86400))) 
                         for _ in range(n_samples)],
            'amount': np.random.exponential(scale=5000, size=n_samples),
            'merchant_id': np.random.randint(1, 500, n_samples),
            'customer_id': np.random.randint(1, 2000, n_samples),
            'merchant_category': np.random.choice(
                ['grocery', 'restaurant', 'travel', 'online_retail', 'entertainment', 'other'],
                n_samples
            ),
            'is_international': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            'device_type': np.random.choice(['mobile', 'web', 'atm'], n_samples),
            'customer_age': np.random.randint(18, 80, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Add engineered features before labeling
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
        
        # Calculate merchant and customer statistics for fraud patterns
        merchant_fraud_rate = df.groupby('merchant_id')['is_international'].mean()
        customer_trans_count = df.groupby('customer_id').size()
        
        df['merchant_fraud_propensity'] = df['merchant_id'].map(merchant_fraud_rate)
        df['customer_transaction_count'] = df['customer_id'].map(customer_trans_count)
        
        # Generate fraud labels based on patterns
        fraud_mask = np.zeros(n_samples, dtype=int)
        
        # Fraud pattern 1: High amount + international + night (30% of fraud)
        pattern1 = (df['amount'] > np.percentile(df['amount'], 85)) & \
                   (df['is_international'] == 1) & (df['is_night'] == 1)
        fraud_idx1 = np.where(pattern1)[0]
        fraud_mask[np.random.choice(fraud_idx1, size=int(len(fraud_idx1) * 0.3), replace=False)] = 1
        
        # Fraud pattern 2: Multiple transactions from different merchants in short time (30% of fraud)
        pattern2 = df['customer_transaction_count'] > np.percentile(
            df['customer_transaction_count'], 80
        )
        fraud_idx2 = np.where(pattern2)[0]
        fraud_mask[np.random.choice(fraud_idx2, size=int(len(fraud_idx2) * 0.2), replace=False)] = 1
        
        # Fraud pattern 3: Random fraud to reach target rate (40% of fraud)
        remaining_fraud = int(n_samples * fraud_rate) - np.sum(fraud_mask)
        random_idx = np.where(fraud_mask == 0)[0]
        fraud_mask[np.random.choice(random_idx, size=remaining_fraud, replace=False)] = 1
        
        df['is_fraud'] = fraud_mask
        
        # Save generated data
        self.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.raw_data_path, index=False)
        logger.info(f"Sample data saved to {self.raw_data_path}")
        logger.info(f"Data shape: {df.shape}, Fraud rate: {df['is_fraud'].mean():.4f}")
        
        return df
    
    def load_raw_data(self) -> pd.DataFrame:
        """Load raw transaction data."""
        return self.load_or_generate()
    
    def load_processed_data(self) -> pd.DataFrame:
        """Load processed data with engineered features."""
        if self.processed_data_path.exists():
            logger.info(f"Loading processed data from {self.processed_data_path}")
            return pd.read_csv(self.processed_data_path)
        
        raise FileNotFoundError(f"Processed data not found at {self.processed_data_path}")
    
    def save_processed_data(self, df: pd.DataFrame) -> None:
        """Save processed data with engineered features."""
        self.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.processed_data_path, index=False)
        logger.info(f"Processed data saved to {self.processed_data_path}")


def split_data(df: pd.DataFrame, 
               test_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets, stratified by fraud label.
    
    Args:
        df: Input DataFrame
        test_size: Fraction for test set
        random_state: Random seed
    
    Returns:
        (train_df, test_df) tuple
    """
    from sklearn.model_selection import train_test_split
    
    if 'is_fraud' not in df.columns:
        logger.warning("'is_fraud' column not found. Using random split.")
        return train_test_split(df, test_size=test_size, random_state=random_state)
    
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['is_fraud']
    )
    
    logger.info(f"Train set: {train_df.shape}, Fraud rate: {train_df['is_fraud'].mean():.4f}")
    logger.info(f"Test set: {test_df.shape}, Fraud rate: {test_df['is_fraud'].mean():.4f}")
    
    return train_df, test_df
