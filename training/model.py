import torch
import torch.nn as nn

import torch.nn as nn


class FailurePredictionModel(nn.Module):
    """
    Neural network model for binary failure prediction.

    This model takes a vector of numerical input features and outputs
    a probability between 0 and 1 indicating the likelihood of failure.
    """

    def __init__(self, input_dim: int):
        """
        Initialize the neural network architecture.

        Args:
            input_dim (int): Number of input features.
        """
        super().__init__()

        # Define the model as a sequence of layers
        self.model = nn.Sequential(
            # Fully connected layer mapping input features to 16 hidden units
            nn.Linear(input_dim, 16),

            # ReLU activation introduces non-linearity
            nn.ReLU(),

            # Output layer producing a single logit
            nn.Linear(16, 1),

            # Sigmoid activation converts logit to probability
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1)
                          containing failure probabilities.
        """
        return self.model(x)
