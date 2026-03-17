#!/usr/bin/env python3
# -*- coding: gbk -*-
import numpy as np


class FixedRateEncoder:
    """Fixed traditional rate encoder"""

    def __init__(self, time_window=32):
        self.time_window = time_window
        self.data_min = None
        self.data_max = None
        self.is_fitted = False

    def fit(self, training_data):
        """Fit the encoder"""
        if len(training_data.shape) == 1:
            training_data = training_data.reshape(-1, 1)

        self.data_min = np.min(training_data, axis=0, keepdims=True)
        self.data_max = np.max(training_data, axis=0, keepdims=True)
        self.is_fitted = True
        return self

    def normalize(self, x):
        """Normalize to [0, 1] range"""
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted first!")

        if len(x.shape) == 1:
            x = x.reshape(1, -1)

        # Ensure dimension matching
        if self.data_min.shape[1] != x.shape[1]:
            raise ValueError(f"Feature dimension mismatch: encoder {self.data_min.shape[1]}, input {x.shape[1]}")

        denominator = self.data_max - self.data_min
        denominator[denominator == 0] = 1.0  # Avoid division by zero

        x_norm = (x - self.data_min) / denominator
        return np.clip(x_norm, 0.0, 1.0)

    def encode(self, x):
        """Encode data"""
        # Normalize
        x_norm = self.normalize(x)

        if len(x_norm.shape) == 1:
            batch_size = 1
            n_channels = x_norm.shape[0]
            x_norm = x_norm.reshape(1, -1)
        else:
            batch_size, n_channels = x_norm.shape

        spikes = np.zeros((batch_size, n_channels, self.time_window), dtype=np.float32)

        for b in range(batch_size):
            for ch in range(n_channels):
                # Simple rate encoding
                value = x_norm[b, ch]
                n_spikes = int(np.round(value * self.time_window))
                n_spikes = np.clip(n_spikes, 0, self.time_window)

                if n_spikes > 0:
                    # Uniform distribution within time window
                    positions = np.linspace(0, self.time_window - 1, n_spikes, dtype=int)
                    spikes[b, ch, positions] = 1.0

        return spikes