"""Tests for the ReLU layer: the forward rule, shapes and dtypes, the backward mask, and finite differences."""

import numpy as np

from wgpt.relu import ReLU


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


def test_forward_keeps_positive_entries_and_zeroes_the_rest():
    """Entries above 0 come out unchanged; entries that are 0 or negative come out as 0."""
    relu = ReLU()
    x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0])
    np.testing.assert_array_equal(relu.forward(x), [0.0, 0.0, 0.0, 0.5, 3.0])


def test_forward_keeps_any_shape():
    """A 1-D, a 3-D and a 4-D input each come back with the same shape and the same values as max(x, 0)."""
    relu = ReLU()
    rng = np.random.default_rng(0)
    for shape in [(7,), (2, 3, 4), (2, 1, 3, 5)]:
        x = rng.standard_normal(shape)
        out = relu.forward(x)
        assert out.shape == shape
        np.testing.assert_array_equal(out, np.where(x > 0, x, 0.0))


def test_forward_keeps_dtype():
    """float32 in gives float32 out; float64 in gives float64 out."""
    relu = ReLU()
    x = np.random.default_rng(1).standard_normal((2, 3))
    assert relu.forward(x.astype(np.float32)).dtype == np.float32
    assert relu.forward(x.astype(np.float64)).dtype == np.float64


def test_forward_does_not_change_its_input():
    """forward leaves the array it was given exactly as it was."""
    relu = ReLU()
    x = np.random.default_rng(2).standard_normal((2, 3, 4))
    before = x.copy()
    relu.forward(x)
    np.testing.assert_array_equal(x, before)


def test_backward_passes_grad_only_where_input_was_above_zero():
    """The blame goes through where the input was above 0, and is 0 where the input was negative or exactly 0."""
    relu = ReLU()
    x = np.array([-1.0, 0.0, 2.0, -3.0, 0.5])
    grad = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    relu.forward(x)
    np.testing.assert_array_equal(relu.backward(grad), [0.0, 0.0, 3.0, 0.0, 5.0])


def test_backward_follows_the_latest_forward_and_keeps_grad_unchanged():
    """backward uses the mask of the most recent forward, keeps the shape, and leaves grad as it was."""
    relu = ReLU()
    relu.forward(np.ones((2, 4)))
    relu.forward(np.array([[-1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]]))
    grad = np.random.default_rng(3).standard_normal((2, 4))
    before = grad.copy()
    dx = relu.backward(grad)
    assert dx.shape == (2, 4)
    np.testing.assert_array_equal(dx, np.where(np.array([[0, 1, 0, 1], [1, 0, 1, 0]]) > 0, grad, 0.0))
    np.testing.assert_array_equal(grad, before)


def test_backward_matches_finite_differences_in_float64():
    """In float64, with no entry within 1e-3 of zero, backward equals the central difference of (forward * R).sum(), within 1e-7."""
    rng = np.random.default_rng(4)
    relu = ReLU()
    x = rng.standard_normal((2, 3, 4))
    x = np.where(np.abs(x) < 1e-3, 0.5, x)
    R = rng.standard_normal((2, 3, 4))
    relu.forward(x)
    dx = relu.backward(R).copy()

    def L():
        return (relu.forward(x) * R).sum()

    np.testing.assert_allclose(dx, central_difference(L, x), rtol=0, atol=1e-7)
