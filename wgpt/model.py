"""The model: token ids in, a score for every possible next token out."""

from dataclasses import dataclass

from wgpt.embedding import Embedding
from wgpt.linear import Linear


@dataclass                      # writes the __init__ for us: Config(vocab_size=87, d_model=64)
class Config:
    """The numbers that set the size of the model. Bigger numbers give a bigger model with the same code."""
    vocab_size: int             # how many tokens the model knows
    d_model: int = 64           # numbers per token: the width of the whole model


class GPT:
    def __init__(self, config, rng):
        self.embedding = Embedding(config.vocab_size, config.d_model, rng)      # token id -> vector
        self.unembedding = Linear(config.d_model, config.vocab_size, rng)       # vector -> one score per token

    def forward(self, ids):
        """Token ids (B, T) -> logits (B, T, V): for each token, a score for every token that could come next."""
        x = self.embedding.forward(ids)         # (B, T, C)
        return self.unembedding.forward(x)      # (B, T, V)
