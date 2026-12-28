"""The model: token ids in, a score for every possible next token out."""

from dataclasses import dataclass

import numpy as np

from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.mlp import MLP
from wgpt.softmax import softmax


@dataclass                      # writes the __init__ for us: Config(vocab_size=87, d_model=64)
class Config:
    """The numbers that set the size of the model. Bigger numbers give a bigger model with the same code."""
    vocab_size: int             # how many tokens the model knows
    d_model: int = 64           # numbers per token: the width of the whole model


class GPT:
    def __init__(self, config, rng):
        self.embedding = Embedding(config.vocab_size, config.d_model, rng)      # token id -> vector
        self.unembedding = Linear(config.d_model, config.vocab_size, rng)       # vector -> one score per token
        self.mlp = MLP(config.d_model, rng)                                     # what is added to each vector before it is scored. Made last, so the two tables above start as they did without it

    def forward(self, ids):
        """Token ids (B, T) -> logits (B, T, V): for each token, a score for every token that could come next."""
        x = self.embedding.forward(ids)         # (B, T, C)
        x = x + self.mlp.forward(x)             # each vector goes on as it is, plus what the MLP has to add to it
        return self.unembedding.forward(x)      # (B, T, V)

    def backward(self, grad):
        """The blame on the logits (B, T, V) goes back through the layers, last to first. Each keeps the blame on its own numbers."""
        grad = self.unembedding.backward(grad)  # (B, T, C)
        grad = grad + self.mlp.backward(grad)   # the add sent each vector two ways, so its blame comes back two ways
        self.embedding.backward(grad)

    def parameters(self):
        """The tables of numbers the model learns, in the order they are used, as (layer, name) pairs. The blame on layer.weight is kept in layer.weight_grad."""
        return [(self.embedding, "weight")] + self.mlp.parameters() + [(self.unembedding, "weight"), (self.unembedding, "bias")]

    def generate(self, ids, count, rng, temperature=1.0):
        """Write on: token ids (T,) -> up to (T + count,), shorter if END is drawn. Every new token is added to the text before the next one is drawn."""
        #the count serves as the limit, but typically we count on the gpt to generate an END token 
        for _ in range(count):
            logits = self.forward(ids[None])[0, -1]                     # a batch of one text; only the scores after its last token count
            probabilities = softmax(logits, temperature)                # (V,)
            token = rng.choice(len(probabilities), p=probabilities)     # by chance, better than greedy picking post softmax; this way an output of 0.4 after softmax has 40% of showing up, instead of only being picked if it is the highest. this allows to avoid loops like "i think i think i think"
            ids = np.append(ids, token)
            if token == 0:                                              # END: the text is over
                break
        return ids
