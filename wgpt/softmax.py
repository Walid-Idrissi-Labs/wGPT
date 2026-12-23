"""Turn scores into probabilities: all of them above zero, and adding up to 1."""

import numpy as np


def softmax(logits, temperature=1.0):
    """Scores (..., V) -> probabilities (..., V). A temperature below 1 plays it safe, above 1 is more adventurous."""
    # only the differences between scores count, so the highest one can be moved to 0: exp then never overflows
    x = (logits - logits.max(axis=-1, keepdims=True)) / temperature
    x = np.exp(x)                               # all positive now. A score 1 higher comes out 2.7 times as big
    return x / x.sum(axis=-1, keepdims=True)    # each row divided by its own total, so it adds up to 1
