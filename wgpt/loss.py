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
        self.surprise, self.targets = surprise, targets                     # backward starts from these
        return right.mean()

    def backward(self):
        """The blame on every score (..., V): how much the loss changes when that score is raised a little."""
        probabilities = np.exp(-self.surprise)                              # the surprise was -ln of them
        wanted = np.eye(probabilities.shape[-1], dtype=probabilities.dtype)[self.targets]   # 1 for the token that came, 0 for the others
        return (probabilities - wanted) / self.targets.size                 # the loss is an average, so each position carries a small share
