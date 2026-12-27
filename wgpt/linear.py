"""Multiply by a table of weights and add a bias. Most of the model is built from this one layer."""

import numpy as np


class Linear:
    def __init__(self, n_in, n_out, rng):
        # the same start as the embedding: random and small. The bias starts at zero, so no output is favoured
        self.weight = 0.02 * rng.standard_normal((n_in, n_out), dtype=np.float32)   # (n_in, n_out)
        self.bias = np.zeros(n_out, dtype=np.float32)                               # (n_out,)

    def forward(self, x):
        """Vectors (..., n_in) -> vectors (..., n_out)."""
        self.x = x                              # backward needs what came in
        return x @ self.weight + self.bias      # each output is a weighted sum of the inputs, plus its bias

    def backward(self, grad):
        """The blame on what went out (..., n_out) -> the blame on what came in (..., n_in). The blame on its own numbers is kept."""
        rows = lambda a: a.reshape(-1, a.shape[-1])             # one row per position, whatever the shape in front
        self.weight_grad = rows(self.x).T @ rows(grad)          # (n_in, n_out): a weight gets its input times the blame on its output, added up over the positions
        self.bias_grad = rows(grad).sum(axis=0)                 # (n_out,): a bias is added to every position, so it gets all of their blame
        return grad @ self.weight.T                             # an input gets the blame of every output, each through the weight that joins them
