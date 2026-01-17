"""
Training script for a binary failure prediction model.

This script:
- loads preprocessed tabular sensor data
- splits the data into training and test sets
- scales input features
- trains a PyTorch neural network
- evaluates the model on unseen data
- saves the trained model for later inference
"""

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import FailurePredictionModel


# ------------------ Configuration ------------------

# Path to the processed dataset containing input features and target label
DATA_PATH = "data/processed_features.csv"

# Output path for the trained model checkpoint
MODEL_OUTPUT_PATH = "artifacts/model.pt"

# Name of the target column in the dataset
TARGET_COLUMN = "failure"


# ------------------ Load Data ------------------

# Load the dataset from CSV into a pandas DataFrame
df = pd.read_csv(DATA_PATH)

# Separate input features (X) and target labels (y)
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]


# ------------------ Train / Test Split ------------------

# Split the data into training and test sets
# test_size=0.2 keeps 20% of the data for evaluation
# random_state ensures reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ------------------ Feature Scaling ------------------

# Standardize features to zero mean and unit variance
# Scaling is fit only on training data to avoid data leakage
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------ Convert to PyTorch Tensors ------------------

# Convert training features to float tensors
X_train = torch.tensor(X_train, dtype=torch.float32)

# Convert training labels to float tensors and reshape to (N, 1)
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

# Convert test features to float tensors
X_test = torch.tensor(X_test, dtype=torch.float32)

# Convert test labels to float tensors and reshape to (N, 1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)


# ------------------ Model Initialization ------------------

# Instantiate the neural network with the correct input dimension
model = FailurePredictionModel(input_dim=X_train.shape[1])

# Binary Cross-Entropy loss for binary classification
criterion = nn.BCELoss()

# Adam optimizer for efficient gradient-based optimization
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# ------------------ Training Loop ------------------

# Number of training epochs
epochs = 20

for epoch in range(epochs):
    # Set model to training mode
    model.train()

    # Reset gradients from previous iteration
    optimizer.zero_grad()

    # Forward pass: compute model predictions
    outputs = model(X_train)

    # Compute loss between predictions and true labels
    loss = criterion(outputs, y_train)

    # Backward pass: compute gradients
    loss.backward()

    # Update model parameters
    optimizer.step()

    # Log training loss every 5 epochs
    if epoch % 5 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")


# ------------------ Model Evaluation ------------------

# Set model to evaluation mode
model.eval()

# Disable gradient computation during evaluation
with torch.no_grad():
    # Generate predictions on test data
    predictions = model(X_test)

    # Convert probabilities to binary labels using a 0.5 threshold
    predicted_labels = (predictions > 0.5).float()

    # Compute classification accuracy
    accuracy = (predicted_labels == y_test).sum() / y_test.shape[0]

print(f"Test Accuracy: {accuracy:.2f}")


# ------------------ Save Model ------------------

# Save model weights and input dimension for later inference
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1]
    },
    MODEL_OUTPUT_PATH
)

print(f"Model saved to {MODEL_OUTPUT_PATH}")
