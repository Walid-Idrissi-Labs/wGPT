"""Tests for the Linear layer: shapes, the x @ W + b rule, the bias, and seeding."""

import numpy as np

from wgpt.linear import Linear

N_IN, N_OUT = 64, 87


def test_weight_and_bias_shapes_dtypes_and_zero_bias():
    """weight is (n_in, n_out) float32; bias is (n_out,) float32 and starts at zero."""
    layer = Linear(N_IN, N_OUT, np.random.default_rng(0))
    assert layer.weight.shape == (N_IN, N_OUT)
    assert layer.weight.dtype == np.float32
    assert layer.bias.shape == (N_OUT,)
    assert layer.bias.dtype == np.float32
    assert np.all(layer.bias == 0)


def test_forward_shapes_and_dtypes():
    """A (2, 5, 64) input gives (2, 5, 87) float32; a 1-D (64,) input gives (87,)."""
    layer = Linear(N_IN, N_OUT, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, N_IN), dtype=np.float32)
    out = layer.forward(x)
    assert out.shape == (2, 5, N_OUT)
    assert out.dtype == np.float32
    out_1d = layer.forward(x[0, 0])
    assert out_1d.shape == (N_OUT,)
    assert out_1d.dtype == np.float32


def test_one_output_matches_a_hand_written_sum():
    """One output number equals the plain Python loop sum over x[i] * weight[i, j], plus bias[j]."""
    layer = Linear(N_IN, N_OUT, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((N_IN,), dtype=np.float32)
    j = 42
    expected = sum(x[i] * layer.weight[i, j] for i in range(N_IN)) + layer.bias[j]
    np.testing.assert_allclose(layer.forward(x)[j], expected, rtol=1e-4, atol=1e-7)


def test_bias_is_added_to_every_output():
    """Setting the bias to 1 makes every output exactly 1 larger."""
    layer = Linear(N_IN, N_OUT, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, N_IN), dtype=np.float32)
    before = layer.forward(x)
    layer.bias[:] = 1
    np.testing.assert_allclose(layer.forward(x), before + 1, atol=1e-6)


def test_same_seed_same_weights_different_seed_different_weights():
    """Equal seeds give equal weights; a different seed gives different weights."""
    a = Linear(N_IN, N_OUT, np.random.default_rng(1))
    b = Linear(N_IN, N_OUT, np.random.default_rng(1))
    c = Linear(N_IN, N_OUT, np.random.default_rng(2))
    np.testing.assert_array_equal(a.weight, b.weight)
    assert not np.array_equal(a.weight, c.weight)
