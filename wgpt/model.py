"""The model: token ids in, a score for every possible next token out."""

from dataclasses import dataclass

import numpy as np

from wgpt.attention import Attention
from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.mlp import MLP
from wgpt.softmax import softmax


@dataclass                      # writes the __init__ for us: Config(vocab_size=87, d_model=64)
class Config:
    """The numbers that set the size of the model. Bigger numbers give a bigger model with the same code."""
    vocab_size: int             # how many tokens the model knows
    d_model: int = 64           # numbers per token: the width of the whole model
    context: int = 128          # how many tokens the model can read at once: the length of the pieces of text it trains on
    n_head: int = 4             # how many heads attention has: each looks back in its own way


class GPT:
    def __init__(self, config, rng):
        self.context = config.context
        self.embedding = Embedding(config.vocab_size, config.d_model, rng)      # token id -> vector: what a token is
        self.unembedding = Linear(config.d_model, config.vocab_size, rng)       # vector -> one score per token
        self.mlp = MLP(config.d_model, rng)                                     # what each token works out alone and adds to its vector. Made after the two tables above, so they start as they did without it
        self.attention = Attention(config.d_model, config.n_head, rng)          # what each token takes from the tokens before it. Made after the three above, for the same reason
        self.position = Embedding(config.context, config.d_model, rng)          # place in the text -> vector: where a token stands. The same kind of table as the embedding, with a row for each place. Made last, for the same reason

    def forward(self, ids):
        """Token ids (B, T) -> logits (B, T, V): for each token, a score for every token that could come next."""
        assert ids.shape[1] <= self.context, "the text is longer than the model can read at once"
        places = np.arange(ids.shape[1])        # (T,): 0, 1, 2, ... where each token stands in its text
        x = self.embedding.forward(ids)         # (B, T, C): what each token is
        x = x + self.position.forward(places)   # (T, C), the same rows added to every text: where each token stands. Without it attention cannot tell the token just before from one far back
        x = x + self.attention.forward(x)       # each vector goes on as it is, plus what it takes from the tokens before it
        x = x + self.mlp.forward(x)             # and on again as it is, plus what the MLP has to add to it
        return self.unembedding.forward(x)      # (B, T, V)

    def backward(self, grad):
        """The blame on the logits (B, T, V) goes back through the layers, last to first. Each keeps the blame on its own numbers."""
        grad = self.unembedding.backward(grad)          # (B, T, C)
        grad = grad + self.mlp.backward(grad)           # the add sent each vector two ways, so its blame comes back two ways
        grad = grad + self.attention.backward(grad)     # the same for the add of attention
        self.position.backward(grad.sum(axis=0))        # (T, C): the row of a place was added to every text, so it gets the blame of all the texts
        self.embedding.backward(grad)

    def parameters(self):
        """The tables of numbers the model learns, in the order they are used, as (layer, name) pairs. The blame on layer.weight is kept in layer.weight_grad."""
        return [(self.embedding, "weight"), (self.position, "weight")] + self.attention.parameters() + self.mlp.parameters() + [(self.unembedding, "weight"), (self.unembedding, "bias")]

    def generate(self, ids, count, rng, temperature=1.0):
        """Write on: token ids (T,) -> up to (T + count,), shorter if END is drawn. Every new token is added to the text before the next one is drawn."""
        #the count serves as the limit, but typically we count on the gpt to generate an END token 
        for _ in range(count):
            recent = ids[-self.context:]                                # the model reads no more than its context: the latest tokens
            logits = self.forward(recent[None])[0, -1]                  # a batch of one text; only the scores after its last token count
            probabilities = softmax(logits, temperature)                # (V,)
            token = rng.choice(len(probabilities), p=probabilities)     # by chance, better than greedy picking post softmax; this way an output of 0.4 after softmax has 40% of showing up, instead of only being picked if it is the highest. this allows to avoid loops like "i think i think i think"
            ids = np.append(ids, token)
            if token == 0:                                              # END: the text is over
                break
        return ids
