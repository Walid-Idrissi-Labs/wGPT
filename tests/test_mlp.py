"""Tests for the MLP block: its parts and starting numbers, forward and backward, the table gradients, and the optimizer step."""

import numpy as np

from wgpt.linear import Linear
from wgpt.mlp import MLP
from wgpt.optimizer import SGD
from wgpt.relu import ReLU

D = 64


def central_difference(f, arr, h=1e-6):
    """Numerical gradient of the number f() with respect to arr, one entry at a time, nudged up and down by h."""
    grad = np.zeros_like(arr)
    for idx in np.ndindex(arr.shape):
        old = arr[idx]
        arr[idx] = old + h
        up = f()
        arr[idx] = old - h
        down = f()
        arr[idx] = old
        grad[idx] = (up - down) / (2 * h)
    return grad


def test_parts_are_built_in_order_from_one_rng():
    """hidden and out are Linear layers and relu is a ReLU; they are drawn in that order from one rng."""
    mlp = MLP(D, np.random.default_rng(0))
    assert isinstance(mlp.hidden, Linear)
    assert isinstance(mlp.relu, ReLU)
    assert isinstance(mlp.out, Linear)
    rng = np.random.default_rng(0)
    hidden = Linear(D, 4 * D, rng)
    out = Linear(4 * D, D, rng)
    np.testing.assert_array_equal(mlp.hidden.weight, hidden.weight)
    np.testing.assert_array_equal(mlp.out.weight, out.weight)


def test_starting_shapes_dtypes_and_zero_biases():
    """hidden.weight is (d, 4d), hidden.bias (4d,), out.weight (4d, d), out.bias (d,), all float32; both biases start at zero."""
    mlp = MLP(D, np.random.default_rng(0))
    assert mlp.hidden.weight.shape == (D, 4 * D)
    assert mlp.hidden.bias.shape == (4 * D,)
    assert mlp.out.weight.shape == (4 * D, D)
    assert mlp.out.bias.shape == (D,)
    for arr in (mlp.hidden.weight, mlp.hidden.bias, mlp.out.weight, mlp.out.bias):
        assert arr.dtype == np.float32
    assert np.all(mlp.hidden.bias == 0)
    assert np.all(mlp.out.bias == 0)


def test_same_seed_same_numbers_other_seed_other_numbers():
    """Equal seeds give equal tables; a different seed gives different tables."""
    a = MLP(D, np.random.default_rng(1))
    b = MLP(D, np.random.default_rng(1))
    c = MLP(D, np.random.default_rng(2))
    np.testing.assert_array_equal(a.hidden.weight, b.hidden.weight)
    np.testing.assert_array_equal(a.out.weight, b.out.weight)
    assert not np.array_equal(a.hidden.weight, c.hidden.weight)
    assert not np.array_equal(a.out.weight, c.out.weight)


def test_forward_gives_shape_dtype_and_the_relu_formula():
    """A (2, 5, 64) float32 input gives a (2, 5, 64) float32 output equal to max(x @ hidden + bias, 0) @ out + bias."""
    mlp = MLP(D, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    out = mlp.forward(x)
    assert out.shape == (2, 5, D)
    assert out.dtype == np.float32
    expected = np.maximum(x @ mlp.hidden.weight + mlp.hidden.bias, 0) @ mlp.out.weight + mlp.out.bias
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_each_position_is_worked_on_alone():
    """Changing the vector at one (b, t) changes the output only at that (b, t)."""
    mlp = MLP(D, np.random.default_rng(0))
    x = np.random.default_rng(2).standard_normal((2, 5, D)).astype(np.float32)
    before = mlp.forward(x).copy()
    x2 = x.copy()
    x2[1, 3] += 1.0
    after = mlp.forward(x2)
    others = np.ones((2, 5), dtype=bool)
    others[1, 3] = False
    np.testing.assert_allclose(after[others], before[others], rtol=0, atol=1e-6)
    assert not np.allclose(after[1, 3], before[1, 3])


def test_forward_does_not_change_its_input():
    """forward leaves x exactly as it was."""
    mlp = MLP(D, np.random.default_rng(0))
    x = np.random.default_rng(3).standard_normal((2, 5, D)).astype(np.float32)
    before = x.copy()
    mlp.forward(x)
    np.testing.assert_array_equal(x, before)


def test_forward_does_not_add_the_input_back():
    """With all four tables set to zero, the output is all zeros whatever the input is."""
    mlp = MLP(D, np.random.default_rng(0))
    for arr in (mlp.hidden.weight, mlp.hidden.bias, mlp.out.weight, mlp.out.bias):
        arr[...] = 0
    x = np.random.default_rng(4).standard_normal((2, 5, D)).astype(np.float32)
    np.testing.assert_array_equal(mlp.forward(x), np.zeros((2, 5, D), dtype=np.float32))


def test_backward_gives_input_blame_and_table_grads_of_table_shapes():
    """backward gives the input blame with x's shape and float32 dtype, and each table grad with its table's shape."""
    mlp = MLP(D, np.random.default_rng(0))
    x = np.random.default_rng(5).standard_normal((2, 5, D), dtype=np.float32)
    grad = np.random.default_rng(6).standard_normal((2, 5, D), dtype=np.float32)
    mlp.forward(x)
    dx = mlp.backward(grad)
    assert dx.shape == x.shape
    assert dx.dtype == np.float32
    assert mlp.hidden.weight_grad.shape == mlp.hidden.weight.shape
    assert mlp.hidden.bias_grad.shape == mlp.hidden.bias.shape
    assert mlp.out.weight_grad.shape == mlp.out.weight.shape
    assert mlp.out.bias_grad.shape == mlp.out.bias.shape


def test_second_backward_overwrites_the_table_grads():
    """After backward on batch A then batch B, the grads equal those of a fresh, identically seeded MLP that only saw batch B."""
    rng = np.random.default_rng(7)
    a_x, a_g = rng.standard_normal((2, 5, D)), rng.standard_normal((2, 5, D))
    b_x, b_g = rng.standard_normal((2, 5, D)), rng.standard_normal((2, 5, D))
    m1 = MLP(D, np.random.default_rng(0))
    m2 = MLP(D, np.random.default_rng(0))
    m1.forward(a_x)
    m1.backward(a_g)
    m1.forward(b_x)
    dx1 = m1.backward(b_g)
    m2.forward(b_x)
    dx2 = m2.backward(b_g)
    np.testing.assert_allclose(dx1, dx2, rtol=1e-5, atol=1e-6)
    for (obj1, name), (obj2, _) in zip(m1.parameters(), m2.parameters()):
        np.testing.assert_allclose(getattr(obj1, name + "_grad"), getattr(obj2, name + "_grad"), rtol=1e-5, atol=1e-6)


def test_backward_matches_finite_differences_in_float64():
    """In float64 with d 3, the input blame and the four table grads equal central differences of (forward * R).sum(), within 1e-6."""
    # seed 11 was chosen so that no pre-activation sits near zero; the asserts below check that
    rng = np.random.default_rng(11)
    mlp = MLP(3, rng)
    mlp.hidden.weight = rng.standard_normal((3, 12))
    mlp.hidden.bias = rng.standard_normal(12)
    mlp.out.weight = rng.standard_normal((12, 3))
    mlp.out.bias = rng.standard_normal(3)
    x = rng.standard_normal((2, 3, 3))
    R = rng.standard_normal((2, 3, 3))
    pre = x @ mlp.hidden.weight + mlp.hidden.bias
    assert np.all(np.abs(pre) > 1e-4)
    assert np.any(pre > 0) and np.any(pre < 0)

    mlp.forward(x)
    dx = mlp.backward(R).copy()
    grads = [getattr(obj, name + "_grad").copy() for obj, name in mlp.parameters()]

    def L():
        return (mlp.forward(x) * R).sum()

    np.testing.assert_allclose(dx, central_difference(L, x), rtol=0, atol=1e-6)
    for grad, (obj, name) in zip(grads, mlp.parameters()):
        np.testing.assert_allclose(grad, central_difference(L, getattr(obj, name)), rtol=0, atol=1e-6)


def test_no_firing_neuron_leaves_only_the_out_bias():
    """With hidden.bias at -100 and small inputs, the output is out.bias everywhere, the input blame and hidden grads are zero, and out.bias_grad is the sum of grad."""
    rng = np.random.default_rng(8)
    mlp = MLP(3, np.random.default_rng(0))
    mlp.hidden.bias[...] = -100
    mlp.out.bias = rng.standard_normal(3).astype(np.float32)
    x = 0.01 * rng.standard_normal((2, 3, 3), dtype=np.float32)
    grad = rng.standard_normal((2, 3, 3), dtype=np.float32)
    out = mlp.forward(x)
    np.testing.assert_allclose(out, np.broadcast_to(mlp.out.bias, (2, 3, 3)), rtol=0, atol=1e-6)
    dx = mlp.backward(grad)
    assert np.all(dx == 0)
    assert np.all(mlp.hidden.weight_grad == 0)
    assert np.all(mlp.hidden.bias_grad == 0)
    np.testing.assert_allclose(mlp.out.bias_grad, grad.sum(axis=(0, 1)), rtol=1e-5, atol=1e-6)


def test_parameters_lists_the_four_tables_in_order():
    """parameters() returns the hidden and out objects' weight and bias, in that order, as the very same objects."""
    mlp = MLP(D, np.random.default_rng(0))
    params = mlp.parameters()
    expected = [(mlp.hidden, "weight"), (mlp.hidden, "bias"), (mlp.out, "weight"), (mlp.out, "bias")]
    assert len(params) == 4
    for (obj, name), (want_obj, want_name) in zip(params, expected):
        assert obj is want_obj
        assert name == want_name


def test_sgd_step_moves_each_table_by_minus_learning_rate_times_its_grad():
    """After forward, backward and one SGD step, each of the four tables equals its copy from before minus learning_rate times its grad."""
    mlp = MLP(D, np.random.default_rng(0))
    x = np.random.default_rng(9).standard_normal((2, 5, D), dtype=np.float32)
    grad = np.random.default_rng(10).standard_normal((2, 5, D), dtype=np.float32)
    mlp.forward(x)
    mlp.backward(grad)
    learning_rate = 0.1
    params = mlp.parameters()
    before = [getattr(obj, name).copy() for obj, name in params]
    grads = [getattr(obj, name + "_grad").copy() for obj, name in params]
    SGD(params, learning_rate).step()
    for (obj, name), b, g in zip(params, before, grads):
        np.testing.assert_allclose(getattr(obj, name), b - learning_rate * g, rtol=1e-6, atol=1e-8)


def test_starting_output_is_small_next_to_the_input():
    """With the starting numbers (d 64, seed 0) and x of scale 0.02, the largest output is below a tenth of the largest input."""
    mlp = MLP(D, np.random.default_rng(0))
    x = 0.02 * np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    out = mlp.forward(x)
    assert np.abs(out).max() < 0.1 * np.abs(x).max()
