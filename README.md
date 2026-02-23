# Intent Classification & Call Routing Service

Customer intent classification service for telecom call center routing.
Classifies customer queries into 9 intent categories and routes to the
appropriate department based on confidence thresholds.

**Tech Stack:** Python 3.7+ · Flask · spaCy · LSTM/DistilBERT · Redis · MongoDB · PostgreSQL

**Timeline:** June 2018 – May 2020

## Intent Categories

| Intent | Department | Threshold |
|---|---|---|
| billing_inquiry | Billing Department | 0.60 |
| technical_support | Technical Support L1 | 0.60 |
| plan_change | Sales & Retention | 0.55 |
| cancellation | Retention Team | 0.75 |
| new_service | New Accounts | 0.55 |
| network_issue | Network Operations | 0.60 |
| device_support | Device Support | 0.55 |
| general_inquiry | General Support | 0.50 |
| complaint | Customer Relations | 0.70 |

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Start databases (Docker)
docker run -d --name redis -p 6379:6379 redis
docker run -d --name mongo -p 27017:27017 mongo
docker run -d --name postgres -p 5432:5432 \
  -e POSTGRES_USER=intent_service \
  -e POSTGRES_PASSWORD=intent_pass_2019 \
  -e POSTGRES_DB=intent_config postgres

# Initialize PostgreSQL
python scripts/init_postgres.py
python scripts/seed_config.py

# Generate training data
python training/generate_sample_data.py

# Run the service
python wsgi.py
```

## API Endpoints

### Predict Intent
```
POST /api/v1/predict
Body: {"text": "My internet has been down since yesterday"}

Response: {
    "intent": "technical_support",
    "confidence": 0.75,
    "route_to": "tech_support_l1",
    "department": "Technical Support - Level 1",
    "cached": false,
    "response_time_ms": 12
}
```

### Batch Predict
```
POST /api/v1/predict/batch
Body: {"queries": [{"text": "..."}, {"text": "..."}]}
```

### Submit Feedback
```
POST /api/v1/feedback
Body: {"request_id": "req-...", "correct_intent": "billing_inquiry", "agent_id": "agent-001"}
```

### Health Check
```
GET /api/v1/health
```

### Metrics
```
GET /api/v1/metrics
```

## Architecture

- **Flask + Gunicorn** — API server
- **spaCy** — Text preprocessing (lemmatization, PII masking)
- **LSTM → DistilBERT** — Intent classification (migrated Oct 2019)
- **Redis** — Prediction cache (1hr TTL)
- **MongoDB** — Prediction logs and agent feedback
- **PostgreSQL** — Routing rules and confidence thresholds

## Testing
```bash
pytest tests/ -v
```

## Model Migration (LSTM → DistilBERT)

The service originally used a Bidirectional LSTM (June 2018). After
DistilBERT was published (Aug 2019), we migrated using shadow inference
mode — running both models on 10% of traffic to compare agreement rates
before promoting DistilBERT to primary in March 2020.