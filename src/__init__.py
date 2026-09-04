"""
Fraud Detection System for Razorpay.

Package for detecting fraudulent transactions using machine learning.
"""

__version__ = '1.0.0'
__author__ = 'Razorpay AI Risk Team'

from .config import Config
from .data_loader import DataLoader
from .features import FeatureEngineer
from .models import FraudDetectionModel
from .train import FraudDetectionTrainer

__all__ = [
    'Config',
    'DataLoader',
    'FeatureEngineer',
    'FraudDetectionModel',
    'FraudDetectionTrainer',
]
