# ChurnVision AI

## Live demo

[Open live demo ↗](https://churnvision-ai.onrender.com)


A customer churn analytics and explainable machine learning portfolio project for Madhukumar S R.

## Features
- Responsive dark analytics dashboard with contract and internet filters, adjustable outreach thresholds, churn segmentation and revenue exposure.
- FastAPI REST backend with OpenAPI documentation at /docs.
- Logistic regression and XGBoost comparison using stratified 60/20/20 training, validation and test data; selection by validation ROC-AUC and decision threshold tuning by validation F1.
- Customer-level prediction, risk bands, signed feature contributions, CSV batch scoring and download.
- ROC and precision-recall curves, confusion matrix, held-out metrics and model feature contribution ranking.

## Run locally
Python 3.12 recommended.
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://localhost:8000. Health check: /health. API documentation: /docs.

## Deployment
Build with the supplied Dockerfile. The web service binds to 0.0.0.0 and the platform PORT environment variable. Render Blueprint configuration uses the free plan and /health endpoint.
```bash
docker build -t churnvision-ai .
docker run --rm -p 8000:8000 churnvision-ai
```

## Data and model limitations
Default dataset: 7,043 reproducible synthetic telecom records, not actual customer records. To use an authorized IBM-compatible CSV locally, set CHURN_DATA_PATH to its path. Required columns: tenure, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, OnlineSecurity, PaymentMethod, PaperlessBilling, Churn. An optional customerID must be pseudonymous. The demo intentionally does not retain uploaded files and should not receive sensitive data. Portfolio scores are descriptive, not independently validated predictions for every row; test metrics are evaluated separately. Risk bands are fixed at 0.4 and 0.7, while the classification threshold is selected on validation data. Revenue exposure is the sum of monthly charges for flagged active customers, not a confirmed loss. Contributions are linear log-odds components or XGBoost tree contributions, not causal effects. No login, persistent database or production security controls are included.

## Tests
```bash
pip install pytest httpx
python -m pytest -q
```
