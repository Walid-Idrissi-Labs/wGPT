"""The loss: one number for how surprised the model was by the tokens that really came next."""

import numpy as np


class CrossEntropyLoss:
    def forward(self, logits, targets):
        """Logits (..., V) and the ids that really came next (...) -> the average surprise. 0 is sure and right, ln V is no idea."""
        scores = logits - logits.max(axis=-1, keepdims=True)                # the highest becomes 0, like in softmax
        total = np.exp(scores).sum(axis=-1, keepdims=True)                  # what softmax divides by
        # takes logits and bascially applies softmax to them, avoiding small probabilities becoming zero (since the loss would become infinite)
        
        surprise = np.log(total) - scores                                   # -ln(e^score / total). The tiny probabilities themselves are never written down
        right = np.take_along_axis(surprise, targets[..., None], axis=-1)   # at each position, only the one for the right token
        return right.mean()
