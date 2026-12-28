"""Where each token thinks alone: a wide layer of neurons, and what the ones that fire write back."""

from wgpt.linear import Linear
from wgpt.relu import ReLU


class MLP:
    def __init__(self, d_model, rng):
        self.hidden = Linear(d_model, 4 * d_model, rng)     # each neuron asks one question about the vector. 4 times as wide, as in GPT-2
        self.relu = ReLU()                                  # a neuron fires, or stays silent
        self.out = Linear(4 * d_model, d_model, rng)        # what the firing neurons have to say, as wide as the vector again

    def forward(self, x):
        """Vectors (B, T, C) -> what to add to each of them (B, T, C). Every vector is worked on alone."""
        return self.out.forward(self.relu.forward(self.hidden.forward(x)))

    def backward(self, grad):
        """The blame on what went out (B, T, C) -> the blame on what came in (B, T, C), back through the three layers, last to first."""
        return self.hidden.backward(self.relu.backward(self.out.backward(grad)))

    def parameters(self):
        """Its four tables of numbers to learn, as (layer, name) pairs: see GPT.parameters."""
        return [(self.hidden, "weight"), (self.hidden, "bias"), (self.out, "weight"), (self.out, "bias")]
