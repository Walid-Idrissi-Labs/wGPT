"""Tests for the Embedding table: shapes, lookup rules, seeding, start values and copies."""

import numpy as np

from wgpt.embedding import Embedding

VOCAB, D = 87, 64


def test_weight_and_output_shapes_and_dtypes():
    """weight is (vocab, d_model) float32; ids of shape (2, 5) give (2, 5, d_model) float32."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    assert emb.weight.shape == (VOCAB, D)
    assert emb.weight.dtype == np.float32
    out = emb.forward(np.zeros((2, 5), dtype=np.uint16))
    assert out.shape == (2, 5, D)
    assert out.dtype == np.float32


def test_same_id_same_vector_anywhere_and_different_ids_differ():
    """The same id gives the same vector at every position; two different ids give different vectors."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    ids = np.array([[3, 7, 3], [7, 3, 9]], dtype=np.uint16)
    out = emb.forward(ids)
    np.testing.assert_array_equal(out[0, 0], out[0, 2])
    np.testing.assert_array_equal(out[0, 0], out[1, 1])
    assert not np.array_equal(out[0, 0], out[0, 1])


def test_forward_equals_one_hot_times_table():
    """forward(ids) is exactly the one-hot matrix times the table, the textbook definition."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    ids = np.array([[0, 5, 86], [12, 12, 3]], dtype=np.uint16)
    expected = np.eye(VOCAB, dtype=np.float32)[ids] @ emb.weight
    np.testing.assert_array_equal(emb.forward(ids), expected)


def test_same_seed_same_table_different_seed_different_table():
    """Equal seeds give equal tables; a different seed gives a different table."""
    a = Embedding(VOCAB, D, np.random.default_rng(1))
    b = Embedding(VOCAB, D, np.random.default_rng(1))
    c = Embedding(VOCAB, D, np.random.default_rng(2))
    np.testing.assert_array_equal(a.weight, b.weight)
    assert not np.array_equal(a.weight, c.weight)


def test_start_values_are_small_and_centred():
    """Values are normal times 0.02: mean close to 0, standard deviation close to 0.02."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    assert abs(emb.weight.mean()) < 0.002
    assert 0.015 < emb.weight.std() < 0.025


def test_forward_returns_a_copy():
    """Changing the returned array leaves the table unchanged."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    before = emb.weight.copy()
    out = emb.forward(np.array([4, 8], dtype=np.uint16))
    out[:] = 0
    np.testing.assert_array_equal(emb.weight, before)


def test_uint16_1d_ids_give_t_by_d_model():
    """A 1-D uint16 array of T ids gives shape (T, d_model)."""
    emb = Embedding(VOCAB, D, np.random.default_rng(0))
    out = emb.forward(np.array([1, 2, 3, 86], dtype=np.uint16))
    assert out.shape == (4, D)
    np.testing.assert_array_equal(out[3], emb.weight[86])
