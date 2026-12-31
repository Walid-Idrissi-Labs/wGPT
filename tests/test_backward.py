"""Tests for the hand-written backward pass: the loss, Linear, Embedding and the whole GPT with attention and its MLP, checked by formulas and finite differences."""

import math

import numpy as np

from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.loss import CrossEntropyLoss
from wgpt.model import GPT, Config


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


def _backward(model, ids, targets):
    """Run forward, the loss and backward on one batch."""
    criterion = CrossEntropyLoss()
    criterion.forward(model.forward(ids), targets)
    model.backward(criterion.backward())


def test_loss_backward_matches_plain_loop():
    """For random (3, 4, 7) scores, backward equals (softmax - one_hot) / 12 from a loop, sums to 0 per position, and is negative only at the target."""
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((3, 4, 7))
    targets = rng.integers(0, 7, size=(3, 4)).astype(np.uint16)
    criterion = CrossEntropyLoss()
    criterion.forward(logits, targets)
    grad = criterion.backward()
    expected = np.zeros_like(logits)
    for i in range(3):
        for j in range(4):
            row = [float(v) for v in logits[i, j]]
            denom = sum(math.exp(v) for v in row)
            for k in range(7):
                expected[i, j, k] = math.exp(row[k]) / denom - (1.0 if k == targets[i, j] else 0.0)
    expected /= 12
    assert grad.shape == logits.shape
    np.testing.assert_allclose(grad, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(grad.sum(axis=-1), 0.0, atol=1e-12)
    is_target = np.zeros(logits.shape, dtype=bool)
    is_target[np.arange(3)[:, None], np.arange(4)[None, :], targets] = True
    assert np.all(grad[is_target] < 0)
    assert np.all(grad[~is_target] > 0)


def test_loss_backward_matches_finite_differences():
    """For float64 logits (2, 3, 5), backward equals the central difference of the loss for every logit, within 1e-8."""
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((2, 3, 5))
    targets = rng.integers(0, 5, size=(2, 3)).astype(np.uint16)
    criterion = CrossEntropyLoss()
    criterion.forward(logits, targets)
    grad = criterion.backward().copy()
    numeric = central_difference(lambda: CrossEntropyLoss().forward(logits, targets), logits)
    np.testing.assert_allclose(grad, numeric, rtol=0, atol=1e-8)


def test_linear_backward_matches_finite_differences():
    """In float64, Linear's weight_grad, bias_grad and returned input grad equal central differences of (forward * R).sum(), within 1e-7."""
    rng = np.random.default_rng(3)
    layer = Linear(4, 5, rng)
    layer.weight = rng.standard_normal((4, 5))
    layer.bias = rng.standard_normal(5)
    x = rng.standard_normal((2, 3, 4))
    R = rng.standard_normal((2, 3, 5))
    layer.forward(x)
    dx = layer.backward(R).copy()
    weight_grad = layer.weight_grad.copy()
    bias_grad = layer.bias_grad.copy()

    def L():
        return (layer.forward(x) * R).sum()

    np.testing.assert_allclose(weight_grad, central_difference(L, layer.weight), rtol=0, atol=1e-7)
    np.testing.assert_allclose(bias_grad, central_difference(L, layer.bias), rtol=0, atol=1e-7)
    np.testing.assert_allclose(dx, central_difference(L, x), rtol=0, atol=1e-7)


def test_linear_backward_formulas_shapes_and_dtypes():
    """For a float32 Linear 64 -> 87 and input (2, 5, 64), the weight and bias grads, the input grad, and a 1-D input follow the formulas, with float32 dtypes."""
    rng = np.random.default_rng(4)
    layer = Linear(64, 87, rng)
    x = rng.standard_normal((2, 5, 64)).astype(np.float32)
    grad = rng.standard_normal((2, 5, 87)).astype(np.float32)
    layer.forward(x)
    dx = layer.backward(grad)
    expected_w = sum(np.outer(x[b, t].astype(np.float64), grad[b, t].astype(np.float64)) for b in range(2) for t in range(5))
    np.testing.assert_allclose(layer.weight_grad, expected_w, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(layer.bias_grad, grad.sum(axis=(0, 1)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dx, grad @ layer.weight.T, rtol=1e-5, atol=1e-6)
    assert dx.shape == x.shape
    assert layer.weight_grad.dtype == np.float32
    assert layer.bias_grad.dtype == np.float32
    assert dx.dtype == np.float32

    x1 = x[0, 0]
    grad1 = grad[0, 0]
    layer.forward(x1)
    dx1 = layer.backward(grad1)
    assert dx1.shape == (64,)
    np.testing.assert_allclose(dx1, grad1 @ layer.weight.T, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(layer.weight_grad, np.outer(x1, grad1), rtol=1e-5, atol=1e-6)


def test_embedding_backward_sums_shares_per_token():
    """With ids [[1, 4, 1], [2, 1, 6]] in 8 rows, row 1 is the sum of its three shares, rows 0, 3, 5, 7 are exactly zero, and backward returns None."""
    rng = np.random.default_rng(5)
    emb = Embedding(8, 3, rng)
    ids = np.array([[1, 4, 1], [2, 1, 6]])
    emb.forward(ids)
    grad = rng.standard_normal((2, 3, 3)).astype(np.float32)
    assert emb.backward(grad) is None
    w = emb.weight_grad
    assert w.shape == emb.weight.shape
    assert w.dtype == emb.weight.dtype
    np.testing.assert_allclose(w[1], grad[0, 0] + grad[0, 2] + grad[1, 1], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(w[4], grad[0, 1], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(w[2], grad[1, 0], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(w[6], grad[1, 2], rtol=1e-5, atol=1e-7)
    for row in [0, 3, 5, 7]:
        assert np.all(w[row] == 0)


def test_model_backward_matches_finite_differences_on_all_202_numbers():
    """For a tiny float64 GPT (vocab 7, d_model 3, context 6) with all sixteen tables random and a batch with repeated tokens, every one of the 202 stored gradients equals its central difference within 1e-7, with some neurons firing and some silent, and attention doing something. The place no text reaches gets a zero position gradient."""
    rng = np.random.default_rng(6)
    model = GPT(Config(vocab_size=7, d_model=3, context=6, n_head=1), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
    assert sum(getattr(layer, name).size for layer, name in model.parameters()) == 202
    ids = rng.integers(0, 7, size=(2, 5))
    targets = rng.integers(0, 7, size=(2, 5))

    def loss():
        return CrossEntropyLoss().forward(model.forward(ids), targets)

    x = model.embedding.weight[ids] + model.position.weight[:5]
    x = x + model.attention.forward(x)
    assert np.any(np.abs(model.attention.shares[:, 0, 4, :] - 0.2) > 0.05)
    pre = x @ model.mlp.hidden.weight + model.mlp.hidden.bias
    assert (pre > 0).any() and (pre <= 0).any()

    _backward(model, ids, targets)
    for layer, name in model.parameters():
        stored = getattr(layer, name + "_grad")
        np.testing.assert_allclose(stored, central_difference(loss, getattr(layer, name)), rtol=0, atol=1e-7)
    assert np.all(model.position.weight_grad[5] == 0)
    assert np.any(model.position.weight_grad[2] != 0)


def test_position_gradient_is_the_sum_over_the_texts():
    """Three copies of one text give the same position and embedding gradients as that one text alone. The loss averages over all predictions, so each copy gives a third of the total."""
    cfg = Config(vocab_size=7, d_model=3, context=6, n_head=1)

    def fresh_model():
        model = GPT(cfg, np.random.default_rng(13))
        table_rng = np.random.default_rng(14)
        for layer, name in model.parameters():
            setattr(layer, name, table_rng.standard_normal(getattr(layer, name).shape))
        return model

    ids = np.tile(np.random.default_rng(15).integers(0, 7, size=(1, 4)), (3, 1))
    targets = np.tile(np.random.default_rng(16).integers(0, 7, size=(1, 4)), (3, 1))
    model_3 = fresh_model()
    _backward(model_3, ids, targets)
    model_1 = fresh_model()
    _backward(model_1, ids[:1], targets[:1])
    np.testing.assert_allclose(model_3.position.weight_grad, model_1.position.weight_grad, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model_3.embedding.weight_grad, model_1.embedding.weight_grad, rtol=0, atol=1e-12)


def test_model_backward_overwrites_previous_gradients():
    """After backward on batch A then batch B, each of the sixteen gradients equals that of a fresh, identically seeded model that only saw batch B."""
    cfg = Config(vocab_size=11, d_model=4, n_head=2)
    rng = np.random.default_rng(7)
    ids_a, targets_a = rng.integers(0, 11, size=(2, 5)), rng.integers(0, 11, size=(2, 5))
    ids_b, targets_b = rng.integers(0, 11, size=(2, 5)), rng.integers(0, 11, size=(2, 5))
    model_1 = GPT(cfg, np.random.default_rng(0))
    model_2 = GPT(cfg, np.random.default_rng(0))
    _backward(model_1, ids_a, targets_a)
    _backward(model_1, ids_b, targets_b)
    _backward(model_2, ids_b, targets_b)
    for (layer_1, name), (layer_2, _) in zip(model_1.parameters(), model_2.parameters()):
        np.testing.assert_allclose(getattr(layer_1, name + "_grad"), getattr(layer_2, name + "_grad"), rtol=1e-10, atol=1e-12)


def test_default_float32_model_gradients_have_right_dtype_and_step_lowers_loss():
    """For the default float32 GPT (vocab 87, seed 0), all sixteen gradients are float32 with their table's shape, and one step of size 1 lowers the loss on the same batch."""
    rng = np.random.default_rng(8)
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    loss_before = CrossEntropyLoss().forward(model.forward(ids), targets)
    _backward(model, ids, targets)
    for layer, name in model.parameters():
        grad = getattr(layer, name + "_grad")
        assert grad.dtype == np.float32
        assert grad.shape == getattr(layer, name).shape
    for layer, name in model.parameters():
        setattr(layer, name, getattr(layer, name) - getattr(layer, name + "_grad"))
    loss_after = CrossEntropyLoss().forward(model.forward(ids), targets)
    assert loss_after < loss_before


def test_backward_leaves_weights_inputs_and_logits_unchanged():
    """backward does not change the sixteen tables, ids, targets, logits, or the grad it was given."""
    rng = np.random.default_rng(9)
    model = GPT(Config(vocab_size=13, d_model=5, n_head=1), rng)
    ids = rng.integers(0, 13, size=(2, 6))
    targets = rng.integers(0, 13, size=(2, 6))
    logits = model.forward(ids)
    criterion = CrossEntropyLoss()
    criterion.forward(logits, targets)
    grad = criterion.backward()
    before = [getattr(layer, name).copy() for layer, name in model.parameters()]
    before += [a.copy() for a in (ids, targets, logits, grad)]
    model.backward(grad)
    after = [getattr(layer, name) for layer, name in model.parameters()]
    after += [ids, targets, logits, grad]
    for b, a in zip(before, after):
        np.testing.assert_array_equal(a, b)


def test_loss_backward_follows_the_latest_forward():
    """One loss object used on two batches in turn: its backward equals that of a fresh one that only saw the second batch."""
    rng = np.random.default_rng(10)
    criterion = CrossEntropyLoss()
    for _ in range(2):
        logits, targets = rng.standard_normal((2, 3, 5)), rng.integers(0, 5, size=(2, 3))
        criterion.forward(logits, targets)
    fresh = CrossEntropyLoss()
    fresh.forward(logits, targets)
    np.testing.assert_array_equal(criterion.backward(), fresh.backward())


def test_model_backward_with_heads_matches_finite_differences_on_all_1007_numbers():
    """For a tiny float64 GPT (vocab 7, d_model 8, context 6) with 2 and with 4 heads and all sixteen tables random, every one of the 1,007 stored gradients equals its central difference within 1e-6."""
    for n_head in (2, 4):
        rng = np.random.default_rng(17)
        model = GPT(Config(vocab_size=7, d_model=8, context=6, n_head=n_head), rng)
        for layer, name in model.parameters():
            setattr(layer, name, rng.standard_normal(getattr(layer, name).shape) * 0.5)
        ids = rng.integers(0, 7, size=(3, 5))
        targets = rng.integers(0, 7, size=(3, 5))

        def loss():
            return CrossEntropyLoss().forward(model.forward(ids), targets)

        _backward(model, ids, targets)
        checked = 0
        for layer, name in model.parameters():
            stored = getattr(layer, name + "_grad")
            np.testing.assert_allclose(stored, central_difference(loss, getattr(layer, name)), rtol=0, atol=1e-6)
            checked += stored.size
        assert checked == 1007


def test_blame_reaches_every_head():
    """With 2 heads, the blame on the query weights is larger than 1e-8 somewhere in the columns of head 0 and somewhere in the columns of head 1."""
    rng = np.random.default_rng(18)
    model = GPT(Config(vocab_size=7, d_model=8, context=6, n_head=2), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape) * 0.5)
    ids = rng.integers(0, 7, size=(3, 5))
    targets = rng.integers(0, 7, size=(3, 5))
    _backward(model, ids, targets)
    grad = model.attention.query.weight_grad
    assert np.any(np.abs(grad[:, 0:4]) > 1e-8)
    assert np.any(np.abs(grad[:, 4:8]) > 1e-8)
