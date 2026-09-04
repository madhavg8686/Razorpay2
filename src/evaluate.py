"""
Evaluation and metrics for fraud detection model.
"""

import logging
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix, 
    classification_report, precision_recall_curve
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate fraud detection model performance."""
    
    def __init__(self, model_path: str):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to trained model
        """
        self.model = joblib.load(model_path)
        self.scaler_path = Path(model_path).parent / "scaler.pkl"
        self.scaler = None
        
        if self.scaler_path.exists():
            self.scaler = joblib.load(self.scaler_path)
            logger.info(f"Loaded scaler from {self.scaler_path}")
    
    def evaluate(self, X_test, y_test, threshold: float = 0.5) -> Dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Decision threshold for fraud
        
        Returns:
            Dictionary with evaluation metrics
        """
        # Get predictions
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'threshold': threshold,
        }
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics['confusion_matrix'] = {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
        }
        
        # Cost analysis
        fp_cost = 2.0  # Cost of blocking legitimate transaction
        fn_cost = 50.0  # Cost of missed fraud
        
        metrics['financial_impact'] = {
            'false_positive_cost': float(fp * fp_cost),
            'false_negative_cost': float(fn * fn_cost),
            'total_cost': float(fp * fp_cost + fn * fn_cost),
        }
        
        # Specificity and Sensitivity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        metrics['specificity'] = specificity
        metrics['sensitivity'] = sensitivity
        
        logger.info("Model Evaluation Results:")
        logger.info(f"  Accuracy:      {metrics['accuracy']:.4f}")
        logger.info(f"  Precision:     {metrics['precision']:.4f}")
        logger.info(f"  Recall:        {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:      {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
        logger.info(f"  Specificity:   {specificity:.4f} (avoid blocking legit transactions)")
        logger.info(f"  Sensitivity:   {sensitivity:.4f} (catch fraud)")
        logger.info(f"\nFinancial Impact:")
        logger.info(f"  False Positive Cost: ${metrics['financial_impact']['false_positive_cost']:.2f}")
        logger.info(f"  False Negative Cost: ${metrics['financial_impact']['false_negative_cost']:.2f}")
        logger.info(f"  Total Cost:          ${metrics['financial_impact']['total_cost']:.2f}")
        
        return metrics, y_pred, y_pred_proba
    
    def analyze_threshold(self, y_test, y_pred_proba) -> pd.DataFrame:
        """
        Analyze model performance at different thresholds.
        
        Args:
            y_test: Test labels
            y_pred_proba: Predicted probabilities
        
        Returns:
            DataFrame with threshold analysis
        """
        thresholds = np.arange(0.1, 1.0, 0.05)
        results = []
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            fp_cost = 2.0
            fn_cost = 50.0
            total_cost = fp * fp_cost + fn * fn_cost
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'false_positives': fp,
                'false_negatives': fn,
                'total_cost': total_cost,
            })
        
        df = pd.DataFrame(results)
        
        logger.info("\nThreshold Analysis:")
        logger.info(df.to_string(index=False))
        
        # Find optimal threshold by F1-score
        best_f1_idx = df['f1_score'].idxmax()
        logger.info(f"\nOptimal threshold (F1): {df.loc[best_f1_idx, 'threshold']:.2f}")
        
        return df
    
    def plot_roc_curve(self, y_test, y_pred_proba, output_path: str = None):
        """
        Plot ROC curve.
        
        Args:
            y_test: Test labels
            y_pred_proba: Predicted probabilities
            output_path: Path to save figure
        """
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Fraud Detection Model')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"ROC curve saved to {output_path}")
        
        return plt
    
    def plot_precision_recall(self, y_test, y_pred_proba, output_path: str = None):
        """
        Plot Precision-Recall curve.
        
        Args:
            y_test: Test labels
            y_pred_proba: Predicted probabilities
            output_path: Path to save figure
        """
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall Curve')
        plt.xlabel('Recall (Sensitivity)')
        plt.ylabel('Precision (1 - False Positive Rate)')
        plt.title('Precision-Recall Curve - Fraud Detection Model')
        plt.legend(loc="best")
        plt.grid(alpha=0.3)
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {output_path}")
        
        return plt
    
    def plot_confusion_matrix(self, y_test, y_pred, output_path: str = None):
        """
        Plot confusion matrix.
        
        Args:
            y_test: Test labels
            y_pred: Predicted labels
            output_path: Path to save figure
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                   xticklabels=['Legitimate', 'Fraud'],
                   yticklabels=['Legitimate', 'Fraud'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix - Fraud Detection Model')
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {output_path}")
        
        return plt
    
    def save_results(self, metrics: Dict, output_path: str):
        """Save evaluation results to JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


def main():
    """Main entry point for evaluation."""
    parser = argparse.ArgumentParser(description='Evaluate fraud detection model')
    parser.add_argument('--model', type=str, default='models/fraud_detector.pkl',
                       help='Path to trained model')
    parser.add_argument('--X_test', type=str, required=False,
                       help='Path to test features (numpy or pickle)')
    parser.add_argument('--y_test', type=str, required=False,
                       help='Path to test labels (numpy or pickle)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Decision threshold for fraud prediction')
    
    args = parser.parse_args()
    
    # For now, this serves as documentation
    logger.info("Evaluation module loaded. Use in Python scripts for model evaluation.")


if __name__ == '__main__':
    main()
