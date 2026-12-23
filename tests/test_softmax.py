"""Tests for softmax: shapes and dtype, row sums, known values, order, shift, overflow, and temperature."""

import numpy as np

from wgpt.softmax import softmax


def test_shapes_and_dtype():
    """A (2, 5, 87) float32 input gives (2, 5, 87) float32; a 1-D (87,) input gives (87,)."""
    x = np.random.default_rng(0).standard_normal((2, 5, 87)).astype(np.float32)
    out = softmax(x)
    assert out.shape == (2, 5, 87)
    assert out.dtype == np.float32
    out_1d = softmax(x[0, 0])
    assert out_1d.shape == (87,)
    assert out_1d.dtype == np.float32


def test_rows_sum_to_one_and_are_not_negative():
    """Each row over the last axis adds up to 1, and no probability is negative."""
    x = np.random.default_rng(1).standard_normal((2, 5, 87))
    out = softmax(x)
    assert np.all(out >= 0)
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, atol=1e-5)


def test_known_numbers():
    """Scores [2, 1, 0, -1] give the standard softmax values 0.6439, 0.2369, 0.0871, 0.0321."""
    out = softmax(np.array([2.0, 1.0, 0.0, -1.0]))
    np.testing.assert_allclose(out, [0.6439, 0.2369, 0.0871, 0.0321], atol=1e-4)


def test_order_is_kept():
    """The largest score gets the largest probability, so the argsort order matches."""
    x = np.random.default_rng(2).permutation(87).astype(np.float64)
    out = softmax(x)
    np.testing.assert_array_equal(np.argsort(out), np.argsort(x))


def test_adding_a_constant_changes_nothing():
    """Adding 100 to every score gives the same probabilities."""
    x = np.random.default_rng(3).standard_normal((2, 5, 87))
    np.testing.assert_allclose(softmax(x + 100), softmax(x), atol=1e-5)


def test_huge_scores_do_not_overflow():
    """Scores of 1000 give finite probabilities that add up to 1, with no numpy warnings."""
    x = np.array([1000.0, 999.0, 0.0], dtype=np.float32)
    original = x.copy()
    with np.errstate(all="raise", under="ignore"):
        out = softmax(x)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out.sum(), 1.0, atol=1e-5)
    np.testing.assert_array_equal(x, original)


def test_temperature():
    """Temperature 2 equals softmax of x / 2; a lower temperature sharpens the top probability."""
    x = np.random.default_rng(4).standard_normal((2, 5, 87))
    np.testing.assert_allclose(softmax(x, 2.0), softmax(x / 2), atol=1e-5)
    top_05 = softmax(x, 0.5).max(axis=-1)
    top_1 = softmax(x, 1.0).max(axis=-1)
    top_2 = softmax(x, 2.0).max(axis=-1)
    assert np.all(top_05 > top_1)
    assert np.all(top_1 > top_2)
