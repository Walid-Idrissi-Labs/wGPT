"""Give every token its own list of numbers: a table with one row per token."""

import numpy as np


class Embedding:
    def __init__(self, vocab_size, d_model, rng):
        # small random numbers to start with: every token is different and none stands out
        # random breaks the symmetry between tokens; 0.02 (GPT-2's value) keeps the numbers small
        self.weight = 0.02 * rng.standard_normal((vocab_size, d_model), dtype=np.float32)   # (V, C)

    def forward(self, ids):
        """Token ids (B, T) -> one vector per token (B, T, C)."""
        self.ids = ids                          # backward needs to know which rows were picked
        return self.weight[ids]                 # picks the rows: a lookup, no arithmetic

    def backward(self, grad):
        """The blame on the vectors (B, T, C) goes back into the table: each row gets what arrived where its token stood."""
        self.weight_grad = np.zeros_like(self.weight)           # (V, C): a token that was not in the text gets no blame
        np.add.at(self.weight_grad, self.ids, grad)             # adds up for a token that stood in several places. A plain [ids] += would keep one share only
