"""The optimizer: moves every number of the model a small step, the way that lowers the loss."""

import math


class SGD:
    def __init__(self, parameters, learning_rate):
        self.parameters = parameters            # which tables to move: (layer, name) pairs, see GPT.parameters
        self.learning_rate = learning_rate      # the size of a step

    def step(self):
        """Every number takes one step against its blame. Call it after backward."""
        for layer, name in self.parameters:
            numbers = getattr(layer, name)                                      # the layer's own array: changing it changes the model
            numbers -= self.learning_rate * getattr(layer, name + "_grad")      # against the blame, because that way the loss goes down


def clip_grad_norm(parameters, max_norm):
    """A cap on the length of a step: if the blame on all the numbers together is longer than max_norm, it is shortened to max_norm. Its direction stays.

    Call it after backward and before step. It returns the length the blame had. Other texts call this gradient clipping, and the length the norm.
    Without it, one step that is too long makes the blame longer, so the next step is longer still, and the model is lost.
    """
    total = 0.0
    for layer, name in parameters:
        grad = getattr(layer, name + "_grad")       # the blame on one table
        total = total + float((grad * grad).sum())  # every number of it squared, and added up
    norm = math.sqrt(total)                         # the length of the whole blame, all the tables together: the root of the sum of the squares, as for any list of numbers

    if norm > max_norm:
        for layer, name in parameters:
            grad = getattr(layer, name + "_grad")   # the layer's own array: changing it changes the blame the step will use
            grad *= max_norm / norm                 # every number shrinks by the same factor, so the blame points the same way and is max_norm long
    return norm
