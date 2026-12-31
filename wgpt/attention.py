"""Where tokens talk to each other: each one asks, those before it answer, and it takes the most from the ones that match best.

The formula, for one text:   softmax(Q Kᵀ / √d) V

With several heads, the numbers of Q, K and V are shared out among them, and each head does this on its own share: it looks back in its own way.
"""

import math

import numpy as np

from wgpt.linear import Linear
from wgpt.softmax import softmax


class Attention:
    def __init__(self, d_model, n_head, rng):
        assert d_model % n_head == 0, "the numbers of a vector must share out evenly among the heads"
        self.n_head = n_head                            # how many heads there are
        self.query = Linear(d_model, d_model, rng)      # makes Q: what each token is looking for
        self.key = Linear(d_model, d_model, rng)        # makes K: what each token offers, a label that a query can match
        self.value = Linear(d_model, d_model, rng)      # makes V: what each token has to say, if it is picked
        self.out = Linear(d_model, d_model, rng)        # turns the mix a token has taken into what is added to its vector

    def forward(self, x):
        """Vectors (B, T, C) -> what to add to each of them (B, T, C). Each token looks at itself and at the tokens before it."""
        B, T, C = x.shape
        H = self.n_head
        D = C // H                                      # how many of the C numbers each head gets
        self.queries = self.query.forward(x)            # (B, T, C): a query for every token of every text
        self.keys = self.key.forward(x)                 # (B, T, C): a key for every token
        self.values = self.value.forward(x)             # (B, T, C): a value for every token. All three are kept: the backward pass needs them

        # A token may not look ahead, or in training it would read the answer. ahead[t, s] is True when token s comes after token t
        ahead = np.zeros((T, T), dtype=bool)
        for t in range(T):
            ahead[t, t + 1:] = True

        self.shares = np.zeros((B, H, T, T), dtype=x.dtype)     # the shares of every head in every text. Kept too. Other texts call them the attention weights
        mixes = np.zeros((B, T, C), dtype=x.dtype)              # what the heads take, side by side: C numbers for each token again
        for b in range(B):                              # one text at a time,
            for h in range(H):                          # and one head at a time, so Q, K and V are plain tables with a row for each token
                own = slice(h * D, (h + 1) * D)         # the numbers of this head: the first D for head 0, the next D for head 1, ...
                Q = self.queries[b, :, own]             # (T, D)
                K = self.keys[b, :, own]                # (T, D)
                V = self.values[b, :, own]              # (T, D)

                scores = Q @ K.T                        # (T, T)  Q Kᵀ: scores[t, s] says how well the query of token t matches the key of token s
                scores = scores / math.sqrt(D)          # (T, T)  / √d, as in GPT-2: a score adds up D products, and this keeps it from growing with D
                scores[ahead] = -np.inf                 # (T, T)  the softmax turns minus infinity into a share of exactly 0
                shares = softmax(scores)                # (T, T)  softmax(...): row t is the share token t takes from each token, and adds up to 1
                mix = shares @ V                        # (T, D)  ... V: for each token, this head's mix of the values

                self.shares[b, h] = shares
                mixes[b, :, own] = mix
        return self.out.forward(mixes)                  # (B, T, C)

    def backward(self, grad):
        """The blame on what went out (B, T, C) -> the blame on what came in (B, T, C). The steps of forward, from the last to the first. Its four layers keep the blame on their own numbers."""
        B, T, C = grad.shape
        H = self.n_head
        D = C // H
        mixes_grad = self.out.backward(grad)            # (B, T, C): the blame on the mix each token took

        queries_grad = np.zeros_like(self.queries)      # (B, T, C): the blame on every query. Each head fills in its own numbers
        keys_grad = np.zeros_like(self.keys)            # (B, T, C)
        values_grad = np.zeros_like(self.values)        # (B, T, C)
        for b in range(B):                              # one text and one head at a time, as in forward
            for h in range(H):
                own = slice(h * D, (h + 1) * D)
                Q = self.queries[b, :, own]             # (T, D)
                K = self.keys[b, :, own]                # (T, D)
                V = self.values[b, :, own]              # (T, D)
                shares = self.shares[b, h]              # (T, T)
                mix_grad = mixes_grad[b, :, own]        # (T, D)

                # back through   mix = shares @ V
                shares_grad = mix_grad @ V.T            # (T, T)
                V_grad = shares.T @ mix_grad            # (T, D)

                # back through   shares = softmax(scores).  The shares of a row add up to 1, so a higher score raises its own share and lowers the others
                row_average = (shares * shares_grad).sum(axis=1)                    # (T,)    for each row: the blame on its shares, weighted by the shares
                scores_grad = shares * (shares_grad - row_average.reshape(T, 1))    # (T, T)  a token ahead had a share of 0, so its score gets no blame

                # back through   scores = Q @ K.T / √d
                scores_grad = scores_grad / math.sqrt(D)    # (T, T)
                Q_grad = scores_grad @ K                # (T, D)
                K_grad = scores_grad.T @ Q              # (T, D)

                queries_grad[b, :, own] = Q_grad
                keys_grad[b, :, own] = K_grad
                values_grad[b, :, own] = V_grad

        # What came in went three ways: into the queries, the keys and the values. So its blame comes back three ways, and is added up
        x_grad = self.query.backward(queries_grad)
        x_grad = x_grad + self.key.backward(keys_grad)
        x_grad = x_grad + self.value.backward(values_grad)
        return x_grad                                   # (B, T, C)

    def parameters(self):
        """Its eight tables of numbers to learn, as (layer, name) pairs: see GPT.parameters."""
        return [(self.query, "weight"), (self.query, "bias"),
                (self.key, "weight"), (self.key, "bias"),
                (self.value, "weight"), (self.value, "bias"),
                (self.out, "weight"), (self.out, "bias")]
