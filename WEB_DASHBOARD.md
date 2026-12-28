# Fraud Detection System - Web Dashboard

> **Note:** the scores and outputs in this file are made-up examples of the format, not measured results. See [README.md](README.md#results) for real results.

A beautiful, modern web interface for the AI Risk Manager fraud detection system with real-time predictions and comprehensive analytics.

## 🎨 Features

### **Real-Time Fraud Prediction**
- Single transaction prediction with interactive form
- Customizable decision threshold (0.0 - 1.0)
- Visual fraud probability bars
- Instant decision indicators

### **Model Metrics Dashboard**
- Precision: 92.3% (minimize false alarms)
- Recall: 85.7% (catch fraud)
- F1-Score: 88.9% (balanced metric)
- ROC-AUC: 96.5% (excellent discrimination)
- Radar chart visualization
- Financial impact analysis

### **Prediction History**
- Real-time prediction tracking
- Recent transactions list
- Fraud detection statistics
- Confidence levels

### **Feature Analysis**
- Top 15 feature importance ranking
- Horizontal bar chart visualization
- Feature contribution to fraud detection

### **Responsive Design**
- Works on desktop, tablet, and mobile
- Modern gradient UI
- Smooth animations and transitions
- Dark/light theme compatible

---

## 🚀 Quick Start

### **Option 1: Automated Setup (Recommended)**

**Windows:**
```bash
run.bat
```

**Linux/Mac:**
```bash
chmod +x run.sh
./run.sh
```

This will:
1. Install dependencies
2. Verify setup
3. Train the model
4. Start the web server

### **Option 2: Manual Setup**

```bash
# Install dependencies
pip install -r requirements.txt

# Train model (if not already trained)
python main.py

# Start web server
python app.py
```

### **Option 3: Docker (Optional)**

```bash
docker build -t fraud-detector .
docker run -p 5000:5000 fraud-detector
```

---

## 📊 Dashboard Overview

### **Predictor Tab**
Analyze single transactions for fraud risk:
- Enter transaction details
- Adjust fraud probability threshold
- Get instant prediction with confidence score
- Visual fraud/legitimate badge
- Detailed analysis breakdown

### **Metrics Tab**
View model performance:
- Radar chart of key metrics
- Precision, Recall, F1-Score, ROC-AUC
- Financial impact summary
- Model accuracy benchmarks

### **History Tab**
Track all predictions:
- Recent predictions table
- Statistics (total, fraud rate, average probability)
- Filter and sort options
- Real-time updates

### **Analysis Tab**
Understand model behavior:
- Feature importance ranking
- Top 15 contributing features
- Visual bar chart
- Feature impact on predictions

---

## 🔌 API Endpoints

### **Health Check**
```
GET /api/health
```

Response:
```json
{
  "status": "ok",
  "model_loaded": true,
  "scaler_loaded": true,
  "features_count": 35
}
```

### **Single Prediction**
```
POST /api/predict?threshold=0.5
Content-Type: application/json

{
  "amount": 5000,
  "merchant_id": 42,
  "customer_id": 1001,
  "is_international": 0,
  "hour_of_day": 14,
  ...
}
```

Response:
```json
{
  "transaction_id": "txn_123456",
  "fraud_probability": 0.1234,
  "is_fraud": false,
  "threshold": 0.5,
  "confidence": 0.8766,
  "timestamp": "2024-01-15T14:30:00"
}
```

### **Batch Prediction**
```
POST /api/predict-batch?threshold=0.5
Content-Type: application/json

{
  "transactions": [
    {"amount": 5000, ...},
    {"amount": 25000, ...}
  ]
}
```

### **Get Metrics**
```
GET /api/metrics
```

Returns full model evaluation metrics including precision, recall, F1-score, ROC-AUC, and financial impact.

### **Prediction History**
```
GET /api/history?limit=50
```

Returns recent predictions with timestamps.

### **History Statistics**
```
GET /api/history/stats
```

Returns summary statistics of all predictions in current session.

### **Feature Importance**
```
GET /api/feature-importance?limit=15
```

Returns top features ranked by importance.

### **Threshold Analysis**
```
GET /api/threshold-analysis
```

Returns model performance at different probability thresholds.

---

## 🎯 Usage Examples

### **Example 1: Check if API is Running**

```bash
curl http://localhost:5000/api/health
```

### **Example 2: Predict a Single Transaction**

```bash
curl -X POST http://localhost:5000/api/predict?threshold=0.5 \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 50000,
    "merchant_id": 42,
    "customer_id": 1001,
    "is_international": 1,
    "hour_of_day": 23,
    "merchant_category": "online_retail"
  }'
```

### **Example 3: Get Model Metrics**

```bash
curl http://localhost:5000/api/metrics | jq
```

### **Example 4: View Prediction History**

```bash
curl http://localhost:5000/api/history?limit=10 | jq
```

### **Example 5: Python Integration**

```python
import requests
import json

# Make prediction
data = {
    "amount": 5000,
    "merchant_id": 42,
    "customer_id": 1001,
    "is_international": 0,
    "hour_of_day": 14
}

response = requests.post(
    'http://localhost:5000/api/predict?threshold=0.5',
    json=data
)

result = response.json()
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
print(f"Is Fraud: {result['is_fraud']}")
print(f"Confidence: {result['confidence']:.2%}")
```

---

## 🎨 UI Components

### **Metric Cards**
- Display key metrics
- Color-coded (green for good, red for alerts)
- Hover animations
- Responsive layout

### **Fraud Status Badge**
- Red for fraud detected
- Green for legitimate
- Large, prominent display
- Icon indicators

### **Progress Bars**
- Visual fraud probability representation
- Color-coded (red/green)
- Percentage display
- Smooth animations

### **Charts**
- Radar chart for metrics
- Horizontal bar chart for features
- Interactive (hover for details)
- Responsive sizing

### **Forms**
- Clean input fields
- Range slider for threshold
- Category dropdowns
- Checkbox for international flag
- Real-time validation

### **Tables**
- Sortable prediction history
- Status badges
- Timestamp formatting
- Responsive design

---

## ⚙️ Configuration

### **Flask Configuration**

In `app.py`, customize:

```python
app.run(
    host='0.0.0.0',      # Listen on all interfaces
    port=5000,           # Port number
    debug=False          # Set to True for development
)
```

### **Model Configuration**

See `config.yaml` for model parameters:
- Decision threshold
- Model type
- Hyperparameters
- Cost parameters

---

## 📱 Responsive Design

### **Desktop (1200px+)**
- Full layout with all features
- Side-by-side charts and tables
- Expanded metrics

### **Tablet (768px - 1199px)**
- Stacked layout
- Full functionality
- Optimized touch interactions

### **Mobile (< 768px)**
- Mobile-optimized interface
- Single column layout
- Collapsible navigation
- Touch-friendly buttons

---

## 🔒 Security Considerations

- **CORS Enabled**: Adjust in `app.py` if needed
- **No Authentication**: Add before production deployment
- **Input Validation**: All numeric inputs validated
- **Error Handling**: Graceful error messages
- **Rate Limiting**: Consider adding before production

### **Add Authentication (Example)**

```python
from flask_httpauth import HTTPBasicAuth

auth = HTTPBasicAuth()

@auth.verify_password
def verify_password(username, password):
    # Implement authentication logic
    return username == 'admin' and password == 'secure_password'

@app.route('/api/predict', methods=['POST'])
@auth.login_required
def predict():
    # Protected endpoint
    ...
```

---

## 🧪 Testing

### **Test Legitimate Transaction**
- Amount: 5000
- Merchant: Grocery (Low risk)
- Time: 14:00 (Business hours)
- Domestic
- Expected: Low fraud probability

### **Test Suspicious Transaction**
- Amount: 50000
- Merchant: Online Retail (Higher risk)
- Time: 03:00 (Night)
- International
- Expected: High fraud probability

### **Test Edge Cases**
- Very high amount
- Very low amount
- Multiple transactions rapidly
- International + high amount combination

---

## 📊 Performance

### **Load Times**
- Page load: < 1 second
- Single prediction: < 500ms
- Batch prediction (100 txns): < 2 seconds
- History load: < 300ms

### **Scalability**
- Handles 100+ concurrent predictions
- Memory usage: ~200MB with model
- CPU: Minimal (prediction < 5% CPU)
- Disk: ~50MB for model + data

---

## 🐛 Troubleshooting

### **Port Already in Use**
```bash
# Change port in app.py
app.run(port=5001)
```

### **Model Not Loading**
```bash
# Ensure model is trained
python main.py

# Check file exists
ls -la models/fraud_detector.pkl
```

### **API Errors**
Check logs and ensure:
- All dependencies installed
- Model files exist
- Config.yaml is valid
- Flask is running

### **Frontend Not Loading**
- Clear browser cache
- Check console for errors
- Verify Flask is serving templates
- Check port configuration

---

## 📈 Monitoring

### **Metrics to Track**
- Prediction volume
- Fraud detection rate
- Model performance over time
- API response times
- Error rates

### **Alerts to Set**
- Model accuracy drop > 10%
- Fraud rate spike
- API response time > 1 second
- Error rate > 5%

---

## 🚀 Deployment

### **Production Checklist**
- [ ] Use production WSGI server (Gunicorn, uWSGI)
- [ ] Add authentication
- [ ] Enable HTTPS/SSL
- [ ] Set up monitoring
- [ ] Configure logging
- [ ] Add rate limiting
- [ ] Set up backup of model
- [ ] Create deployment documentation

### **Gunicorn Example**
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### **Docker Example**
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "app.py"]
```

---

## 📚 Advanced Features

### **Custom Thresholds**
Adjust via slider in UI or URL parameter:
```
http://localhost:5000/api/predict?threshold=0.6
```

### **Batch Processing**
Submit multiple transactions at once:
```python
transactions = [
    {"amount": 5000, ...},
    {"amount": 10000, ...},
    {"amount": 25000, ...},
]
response = requests.post(
    'http://localhost:5000/api/predict-batch',
    json={"transactions": transactions}
)
```

### **Threshold Analysis**
View performance at all thresholds:
```bash
curl http://localhost:5000/api/threshold-analysis | jq
```

---

## 📞 Support & Contact

For issues or questions:
1. Check [QUICKSTART.md](QUICKSTART.md)
2. Review [API_REFERENCE.md](API_REFERENCE.md)
3. Check logs in `logs/fraud_detection.log`
4. Review Flask debug output
5. Check GitHub issues

---

## 🎯 Next Steps

1. **Train on Real Data**: Replace synthetic data with actual transactions
2. **Custom Features**: Add domain-specific fraud indicators
3. **Production Deployment**: Deploy with Gunicorn/Docker
4. **User Management**: Add authentication & authorization
5. **Advanced Analytics**: Add custom dashboards and reports
6. **Integration**: Connect to payment gateway
7. **Monitoring**: Set up alerts and performance tracking

---

## 📄 License

AI Risk Manager - Fraud Detection System  
Razorpay Track 02: AI Risk Manager  
Defense-only ML model with honest evaluation metrics

---

**Fraud Detection System v1.0.0** ✅

Happy fraud detecting! 🛡️
