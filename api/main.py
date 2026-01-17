"""
FastAPI service for failure prediction using a trained PyTorch model.

This API exposes:
- a health check endpoint
- a prediction endpoint that returns the probability of failure
  based on sensor input features
"""

import torch
from fastapi import FastAPI
import numpy as np

from training.model import FailurePredictionModel
from api.schema import PredictionRequest


# ------------------ FastAPI App Initialization ------------------

# Create the FastAPI application with a descriptive title
app = FastAPI(title="Failure Prediction API")

# Path to the serialized PyTorch model checkpoint
MODEL_PATH = "artifacts/model.pt"


# ------------------ Load Model ------------------

# Load the saved checkpoint from disk
# map_location="cpu" ensures compatibility even if the model was trained on GPU
checkpoint = torch.load(MODEL_PATH, map_location="cpu")

# Reconstruct the model architecture using the stored input dimension
model = FailurePredictionModel(input_dim=checkpoint["input_dim"])

# Load trained weights into the model
model.load_state_dict(checkpoint["model_state_dict"])

# Set the model to evaluation mode
# This disables training-specific behavior such as dropout
model.eval()


# ------------------ Health Check Endpoint ------------------

@app.get("/health")
def health():
    """
    Health check endpoint.

    Returns:
        dict: Simple status response used for service monitoring.
    """
    return {"status": "ok"}


# ------------------ Prediction Endpoint ------------------

@app.post("/predict")
def predict(request: PredictionRequest):
    """
    Predict the probability of failure based on input sensor data.

    Args:
        request (PredictionRequest): Input payload containing sensor values.

    Returns:
        dict: Failure probability and binary prediction.
    """

    # Convert input features into a NumPy array
    # The order of features must match the order used during training
    features = np.array(
        [
            request.temperature,
            request.pressure,
            request.vibration,
            request.humidity
        ],
        dtype=np.float32
    ).reshape(1, -1)  # Reshape to (batch_size=1, num_features)

    # Disable gradient computation for inference
    # This improves performance and reduces memory usage
    with torch.no_grad():
        probability = model(torch.tensor(features)).item()

    # Convert probability into a binary classification
    # Threshold of 0.5 is used for failure vs. non-failure
    prediction = 1 if probability >= 0.5 else 0

    # Return both the raw probability and the final prediction
    return {
        "failure_probability": round(probability, 4),
        "prediction": prediction
    }