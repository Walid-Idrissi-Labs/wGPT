"""Keep what is above zero and drop the rest. Without this, two Linear layers in a row would be no more than one."""

import numpy as np


class ReLU:
    def forward(self, x):
        """Numbers of any shape -> the same numbers, with everything below zero set to 0."""
        self.passed = x > 0                     # backward needs to know which ones got through
        return np.maximum(x, 0)

    def backward(self, grad):
        """The blame on what went out -> the blame on what came in. A number that was set to 0 did nothing, so it gets none."""
        return grad * self.passed
