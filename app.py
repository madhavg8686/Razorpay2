"""
Flask application for Fraud Detection System.

Provides REST API and web dashboard for fraud prediction and monitoring.
"""

from flask import Flask, Response, render_template, request, jsonify, stream_with_context
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from datetime import datetime
from time import perf_counter
from queue import Queue, Empty
from threading import Lock
import json
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from config import Config
from models import FraudDetectionModel
from evaluate import ModelEvaluator

# Setup Flask app
app = Flask(__name__)
CORS(app)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model and scaler
model = None
scaler = None
features = None
config = None
evaluator = None

# Prediction history for monitoring
prediction_history = []
event_subscribers = set()
event_subscribers_lock = Lock()


def publish_prediction(prediction):
    """Push a prediction to all connected dashboard streams."""
    with event_subscribers_lock:
        subscribers = list(event_subscribers)
    for subscriber in subscribers:
        subscriber.put(prediction)


def load_model():
    """Load trained model and scaler."""
    global model, scaler, features, config, evaluator
    
    model_path = Path('models/fraud_detector.pkl')
    scaler_path = Path('models/scaler.pkl')
    features_path = Path('models/feature_names.pkl')
    
    try:
        if model_path.exists():
            model = joblib.load(model_path)
            if hasattr(model, 'n_jobs'):
                model.n_jobs = 1
            logger.info("Model loaded successfully")
        else:
            logger.warning("Model not found. Run main.py first.")
            
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
            logger.info("Scaler loaded successfully")
            
        if features_path.exists():
            features = joblib.load(features_path)
            logger.info(f"Loaded {len(features)} feature names")
        
        # Load config
        config = Config()
        
        # Load evaluator if model exists
        if model_path.exists():
            evaluator = ModelEvaluator(str(model_path))
            logger.info("Evaluator loaded successfully")
            
    except Exception as e:
        logger.error(f"Failed to load model: {e}")


# Load artifacts before serving traffic so the first request does not pay startup cost.
load_model()


@app.before_request
def before_request():
    """Load model on first request."""
    if model is None:
        load_model()


@app.route('/')
def index():
    """Serve main dashboard."""
    return render_template('dashboard.html')


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'features_count': len(features) if features else 0,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict fraud on a single transaction.
    
    Expected JSON:
    {
        "amount": 5000,
        "merchant_id": 42,
        "customer_id": 1001,
        "is_international": 0,
        "hour_of_day": 14,
        ... (other features)
    }
    """
    if model is None or scaler is None or features is None:
        return jsonify({'error': 'Model not loaded. Run main.py first.'}), 500
    
    started_at = perf_counter()
    try:
        data = request.get_json(silent=True) or {}
        transaction_id = data.get('transaction_id', f"txn_{datetime.now().timestamp()}")
        
        # Extract features in correct order
        X = np.array([[data.get(f, 0) for f in features]], dtype=np.float32)
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Predict
        fraud_prob = float(model.predict_proba(X_scaled)[0, 1])
        
        # Get custom threshold from request (default 0.5)
        threshold = request.args.get('threshold', 0.5, type=float)
        is_fraud = fraud_prob > threshold
        
        # Calculate confidence
        confidence = max(fraud_prob, 1 - fraud_prob)
        
        # Create prediction record
        prediction = {
            'transaction_id': transaction_id,
            'fraud_probability': fraud_prob,
            'is_fraud': bool(is_fraud),
            'threshold': threshold,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat(),
            'latency_ms': round((perf_counter() - started_at) * 1000, 3),
        }
        
        # Store in history (keep last 1000)
        prediction_history.append(prediction)
        if len(prediction_history) > 1000:
            prediction_history.pop(0)
        publish_prediction(prediction)
        
        return jsonify(prediction)
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/events', methods=['GET'])
def events():
    """Stream new predictions to dashboards as server-sent events."""
    subscriber = Queue()
    with event_subscribers_lock:
        event_subscribers.add(subscriber)

    @stream_with_context
    def generate():
        try:
            yield 'event: ready\ndata: {"status":"connected"}\n\n'
            while True:
                try:
                    prediction = subscriber.get(timeout=20)
                    yield f'event: prediction\ndata: {json.dumps(prediction)}\n\n'
                except Empty:
                    yield ': heartbeat\n\n'
        finally:
            with event_subscribers_lock:
                event_subscribers.discard(subscriber)

    return Response(generate(), mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
        'Connection': 'keep-alive',
    })


@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """
    Predict fraud on multiple transactions.
    
    Expected JSON:
    {
        "transactions": [
            {"amount": 5000, ...},
            {"amount": 25000, ...},
        ]
    }
    """
    if model is None or scaler is None or features is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        transactions = data.get('transactions', [])
        
        if not transactions:
            return jsonify({'error': 'No transactions provided'}), 400
        
        # Extract features for all transactions
        X = np.array([
            [t.get(f, 0) for f in features]
            for t in transactions
        ], dtype=np.float32)
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        fraud_probs = model.predict_proba(X_scaled)[:, 1]
        
        threshold = request.args.get('threshold', 0.5, type=float)
        predictions = []
        
        for i, (txn, prob) in enumerate(zip(transactions, fraud_probs)):
            prediction = {
                'transaction_id': txn.get('transaction_id', f"txn_{i}"),
                'fraud_probability': float(prob),
                'is_fraud': bool(prob > threshold),
                'confidence': float(max(prob, 1-prob)),
            }
            predictions.append(prediction)
            prediction_history.append(prediction)
            publish_prediction(prediction)
        
        # Keep history size manageable
        if len(prediction_history) > 1000:
            del prediction_history[:len(predictions)]
        
        return jsonify({
            'count': len(predictions),
            'fraud_count': sum(1 for p in predictions if p['is_fraud']),
            'predictions': predictions,
        })
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        return jsonify({'error': str(e)}), 400


@app.route('/api/metrics', methods=['GET'])
def metrics():
    """Get model metrics summary."""
    if not Path('results/evaluation_report.json').exists():
        return jsonify({'error': 'No evaluation report found. Run main.py first.'}), 404
    
    try:
        import json
        with open('results/evaluation_report.json') as f:
            metrics_data = json.load(f)
        return jsonify(metrics_data)
    except Exception as e:
        logger.error(f"Failed to load metrics: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def history():
    """Get prediction history."""
    limit = request.args.get('limit', 50, type=int)
    return jsonify({
        'count': len(prediction_history),
        'predictions': prediction_history[-limit:],
    })


@app.route('/api/history/stats', methods=['GET'])
def history_stats():
    """Get statistics from prediction history."""
    if not prediction_history:
        return jsonify({
            'total': 0,
            'fraud_detected': 0,
            'fraud_rate': 0,
            'avg_probability': 0,
        })
    
    fraud_count = sum(1 for p in prediction_history if p.get('is_fraud', False))
    avg_prob = np.mean([p.get('fraud_probability', 0) for p in prediction_history])
    latencies = [p.get('latency_ms', 0) for p in prediction_history]
    
    return jsonify({
        'total': len(prediction_history),
        'fraud_detected': fraud_count,
        'fraud_rate': fraud_count / len(prediction_history),
        'avg_probability': float(avg_prob),
        'avg_latency_ms': float(np.mean(latencies)) if latencies else 0,
        'last_seen': prediction_history[-1].get('timestamp'),
    })


@app.route('/api/feature-importance', methods=['GET'])
def feature_importance():
    """Get feature importance ranking."""
    try:
        if Path('results/feature_importance.csv').exists():
            df = pd.read_csv('results/feature_importance.csv')
            top_n = request.args.get('limit', 15, type=int)
            top_features = df.head(top_n).to_dict('records')
            return jsonify({'features': top_features})
        else:
            return jsonify({'error': 'Feature importance not found'}), 404
    except Exception as e:
        logger.error(f"Failed to load feature importance: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/threshold-analysis', methods=['GET'])
def threshold_analysis():
    """Get threshold analysis data."""
    try:
        if Path('results/threshold_analysis.csv').exists():
            df = pd.read_csv('results/threshold_analysis.csv')
            return jsonify(df.to_dict('records'))
        else:
            return jsonify({'error': 'Threshold analysis not found'}), 404
    except Exception as e:
        logger.error(f"Failed to load threshold analysis: {e}")
        return jsonify({'error': str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors."""
    logger.error(f"Server error: {e}")
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    logger.info("Starting Fraud Detection API Server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
