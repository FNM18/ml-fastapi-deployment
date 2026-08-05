# Project 2 — ML Model Deployment with FastAPI & Docker

## Overview
This project demonstrates an **end-to-end machine learning pipeline** for predictive maintenance, covering **model training, evaluation, API deployment, and containerization**.

The goal is to show how a trained ML model can be **reliably deployed as a production-ready service**, rather than focusing on complex model architectures.

---

## Business Problem
Unplanned machine failures cause downtime, increased maintenance costs, and operational risk.

**Objective:**  
Predict whether a machine component is likely to fail based on historical sensor data, enabling proactive maintenance decisions.

---

## Key Features
- Train a machine learning model using **PyTorch**
- Save and load trained model artifacts
- Expose predictions via a **FastAPI REST API**
- Containerize the service using **Docker**
- Clean, modular project structure suitable for production environments

---

## Tech Stack
- **Python 3.10+**
- **PyTorch** – model training and inference
- **FastAPI** – REST API for real-time predictions
- **Uvicorn** – ASGI server
- **Docker** – containerized deployment
- **NumPy / Pandas** – data handling
- **Scikit-learn** – preprocessing and evaluation utilities

---

## Project Structure
```
project-2-ml-api/
│
├── data/
│ └── sample_data.csv
│
├── training/
│ ├── train.py # Model training script
│ └── model.py # PyTorch model definition
│
├── api/
│ ├── main.py # FastAPI application
│ └── schema.py # Model schema
│
├── artifacts/
│ └── model.pt # Saved model artifact
│
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

## Model Description
- **Model type:** Lightweight neural network / logistic-style classifier
- **Input:** Numerical sensor features
- **Output:** Failure probability (binary classification)
- **Evaluation metrics:** Accuracy, Precision, Recall

The model is intentionally kept simple to prioritize:
- Interpretability
- Stability
- Ease of deployment
- Fast inference

---

## Training the Model
Run the training script:

```bash
python model/train.py
```



## 🌐 Running the API Locally
#### Install dependencies
```bash
pip install -r requirements.txt
```

#### Start the API server
```bash
uvicorn api.main:app --reload
```

#### API will be available at:
http://127.0.0.1:8000

## 🔌 API Endpoints
#### Health Check
```
GET /health
```
#### Response:
```
{
  "status": "ok"
}
```

#### Predict Failure
```
POST /predict
```

#### Request body:
```
{
  "temperature": 12.3,
  "pressure": 5.0,
  "vibration": 2.3,
  "humidity": 63
}
```

#### Response:
```
{
  "failure_probability": 0.83,
  "prediction": "FAILURE"
}
```

## 🐳 Docker Deployment
#### Build the image
```bash
docker build -t ml-fastapi-service .
```

#### Run the container
```
docker run -p 8000:8000 ml-fastapi-service
```
