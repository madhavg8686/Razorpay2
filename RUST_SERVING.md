# Production serving and hosting

## Current state

The dashboard receives decision events over Server-Sent Events and shows live health, decision events, and measured server latency. The current model is a scikit-learn Random Forest stored as `models/fraud_detector.pkl`; it is Python-specific and cannot be loaded directly by Rust.

The local API currently measures model scoring latency with `latency_ms`. After pinning single-row inference to one worker, the current environment measured roughly 14-22 ms per request. Treat that as a local baseline, not a production SLA.

## Recommended Rust architecture

```text
payment event -> Rust gateway (Axum) -> bounded queue/cache -> Rust ONNX runtime -> decision
                                      \-> Python retraining and evaluation pipeline
```

1. Export the trained estimator and preprocessing pipeline to ONNX.
2. Load the ONNX model once at Rust process startup with `ort` or `tract`.
3. Keep feature ordering and threshold configuration versioned with the model.
4. Use `tokio` and a bounded channel for ingestion; reject or shed load before memory grows without limit.
5. Return a compact response such as `{decision, probability, model_version, latency_us}`.
6. Keep Flask for the analyst dashboard and retraining/admin workflows, not the payment decision path.

Rust will reduce request overhead and provide predictable concurrency, but the model format and feature engineering must also be moved out of Python. A Rust proxy in front of the existing Flask endpoint will improve routing and TLS handling, but it will not make Random Forest inference millisecond-level.

## Hosting options

### Fastest demo

Build the included `Dockerfile` and run it behind a reverse proxy. It uses Gunicorn with threaded workers so the dashboard's SSE connections do not block prediction requests. The image trains demo artifacts during build because model files are intentionally excluded from git.

```bash
docker build -t razorpay-risk-desk .
docker run --rm -p 5000:5000 razorpay-risk-desk
```

For real data, replace the build-time training step with a versioned model artifact download from object storage.

### Production AWS

- **Rust gateway:** ECS Fargate or EKS behind an Application Load Balancer.
- **Model artifacts:** S3, copied into an immutable container image during release.
- **Streaming:** MSK/Kafka or Kinesis for transaction events.
- **Online features:** ElastiCache Redis or DynamoDB for velocity and customer counters.
- **Dashboard/API:** a separate Flask container on ECS; protect it with Cognito or an internal ALB.
- **Observability:** CloudWatch metrics plus distributed traces; alert on p95 latency, queue depth, and model drift.

### Simpler managed hosting

- **Render, Railway, or Fly.io:** host the dashboard/API container for a demo or internal review.
- **Google Cloud Run or Azure Container Apps:** good for the Flask service with scale-to-zero; avoid scale-to-zero for a strict latency SLA.
- **Kubernetes:** use only when traffic, team ownership, or compliance justifies the operational overhead.

## Minimum production controls

- Do not use the Flask development server for payment traffic.
- Put authentication and rate limiting at the edge.
- Store prediction history in a durable database, not the in-memory list.
- Add idempotency keys and a timeout/fallback decision policy.
- Monitor p50/p95/p99 latency, false-positive rate, false-negative rate, and feature drift.
- Never train or evaluate using future transaction information in customer/merchant aggregates; use time-aware feature windows for real data.
