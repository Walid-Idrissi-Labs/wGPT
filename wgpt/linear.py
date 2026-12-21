"""Multiply by a table of weights and add a bias. Most of the model is built from this one layer."""

import numpy as np


class Linear:
    def __init__(self, n_in, n_out, rng):
        # the same start as the embedding: random and small. The bias starts at zero, so no output is favoured
        self.weight = 0.02 * rng.standard_normal((n_in, n_out), dtype=np.float32)   # (n_in, n_out)
        self.bias = np.zeros(n_out, dtype=np.float32)                               # (n_out,)

    def forward(self, x):
        """Vectors (..., n_in) -> vectors (..., n_out)."""
        return x @ self.weight + self.bias      # each output is a weighted sum of the inputs, plus its bias
