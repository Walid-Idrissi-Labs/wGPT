"""Give every token its own list of numbers: a table with one row per token."""

import numpy as np


class Embedding:
    def __init__(self, vocab_size, d_model, rng):
        # small random numbers to start with: every token is different and none stands out
        # random breaks the symmetry between tokens; 0.02 (GPT-2's value) keeps the numbers small
        self.weight = 0.02 * rng.standard_normal((vocab_size, d_model), dtype=np.float32)   # (V, C)

    def forward(self, ids):
        """Token ids (B, T) -> one vector per token (B, T, C)."""
        return self.weight[ids]                 # picks the rows: a lookup, no arithmetic
