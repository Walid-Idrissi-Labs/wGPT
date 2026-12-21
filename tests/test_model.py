"""Tests for the GPT model: config defaults, table shapes, the embedding start, forward, and position rules."""

import numpy as np

from wgpt.embedding import Embedding
from wgpt.model import GPT, Config

VOCAB, D = 87, 64


def test_config_defaults_and_override():
    """d_model defaults to 64; an explicit d_model is kept and sets the table sizes."""
    assert Config(vocab_size=VOCAB).d_model == 64
    small = Config(vocab_size=VOCAB, d_model=16)
    assert small.d_model == 16
    model = GPT(small, np.random.default_rng(0))
    assert model.embedding.weight.shape == (VOCAB, 16)
    assert model.unembedding.weight.shape == (16, VOCAB)


def test_table_shapes_for_default_config():
    """embedding.weight is (vocab, d_model); unembedding weight is (d_model, vocab) and bias is (vocab,)."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    assert model.embedding.weight.shape == (VOCAB, D)
    assert model.unembedding.weight.shape == (D, VOCAB)
    assert model.unembedding.bias.shape == (VOCAB,)


def test_embedding_table_matches_a_plain_embedding():
    """The first thing built from the rng is the embedding table, equal to Embedding(87, 64, default_rng(0))."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    alone = Embedding(VOCAB, D, np.random.default_rng(0))
    np.testing.assert_array_equal(model.embedding.weight, alone.weight)


def test_forward_shape_and_formula():
    """Logits for (2, 5) ids are (2, 5, 87) float32 and equal table[ids] @ unembedding + bias."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    logits = model.forward(ids)
    assert logits.shape == (2, 5, VOCAB)
    assert logits.dtype == np.float32
    expected = model.embedding.weight[ids] @ model.unembedding.weight + model.unembedding.bias
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-7)


def test_each_position_depends_only_on_its_own_token():
    """The same id gives the same logits at two positions; changing one id changes only that position."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[5, 9, 5, 2]], dtype=np.uint16)
    base = model.forward(ids)
    # close, not identical: a maths library may add up two rows of one product in a different order
    np.testing.assert_allclose(base[0, 0], base[0, 2], rtol=0, atol=1e-7)

    changed = ids.copy()
    changed[0, 1] = 40
    out = model.forward(changed)
    assert not np.array_equal(out[0, 1], base[0, 1])
    np.testing.assert_array_equal(out[0, [0, 2, 3]], base[0, [0, 2, 3]])


def test_untrained_logits_are_tiny():
    """Before training, every logit has absolute value below 0.05 with the default sizes."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.arange(VOCAB, dtype=np.uint16).reshape(1, VOCAB)
    assert np.abs(model.forward(ids)).max() < 0.05
