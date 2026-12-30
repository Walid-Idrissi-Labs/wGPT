"""Tests for SGD: the parameter list, in-place steps on plain and real arrays, learning rate 0, newest gradients, downhill training, and the cap on the length of a step (clip_grad_norm)."""

import types

import numpy as np

from wgpt.loss import CrossEntropyLoss
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD, clip_grad_norm


def train_round(model, criterion, optimizer, ids, targets):
    """One forward, loss, backward and step on a batch."""
    logits = model.forward(ids)
    criterion.forward(logits, targets)
    model.backward(criterion.backward())
    optimizer.step()


def loss_of(model, criterion, ids, targets):
    """The loss on a batch, without changing anything."""
    return criterion.forward(model.forward(ids), targets)


def numbers(model):
    """Copies of the sixteen arrays the optimizer is meant to move."""
    return [getattr(layer, name).copy() for layer, name in model.parameters()]


def test_parameters_lists_sixteen_pairs_in_order():
    """model.parameters() gives exactly sixteen pairs: embedding weight, position weight, attention query, key, value and out weight and bias, MLP hidden weight and bias, MLP out weight and bias, unembedding weight and bias, in that order."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    pairs = model.parameters()
    assert len(pairs) == 16
    expected = [
        (model.embedding, "weight"),
        (model.position, "weight"),
        (model.attention.query, "weight"),
        (model.attention.query, "bias"),
        (model.attention.key, "weight"),
        (model.attention.key, "bias"),
        (model.attention.value, "weight"),
        (model.attention.value, "bias"),
        (model.attention.out, "weight"),
        (model.attention.out, "bias"),
        (model.mlp.hidden, "weight"),
        (model.mlp.hidden, "bias"),
        (model.mlp.out, "weight"),
        (model.mlp.out, "bias"),
        (model.unembedding, "weight"),
        (model.unembedding, "bias"),
    ]
    for (layer, name), (want_layer, want_name) in zip(pairs, expected):
        assert layer is want_layer
        assert name == want_name


def test_step_moves_a_plain_array_in_place():
    """A step with rate 0.1 on w = [1, 2, 3] and w_grad = [0.5, -1, 2] gives [0.95, 2.1, 2.8] in the same array, returns None, and leaves the gradient alone."""
    holder = types.SimpleNamespace(w=np.array([1.0, 2.0, 3.0]), w_grad=np.array([0.5, -1.0, 2.0]))
    w_before = holder.w
    optimizer = SGD([(holder, "w")], 0.1)
    result = optimizer.step()
    assert result is None
    assert holder.w is w_before
    np.testing.assert_allclose(holder.w, [0.95, 2.1, 2.8], rtol=1e-10)
    np.testing.assert_array_equal(holder.w_grad, [0.5, -1.0, 2.0])


def test_real_model_moves_by_rate_times_gradient_in_place():
    """After one round with rate 0.5, each of the sixteen float32 arrays is its old value minus 0.5 times its gradient, in the same object."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 0.5)
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    logits = model.forward(ids)
    criterion.forward(logits, targets)
    model.backward(criterion.backward())
    before = numbers(model)
    grads = [getattr(layer, name + "_grad").copy() for layer, name in model.parameters()]
    arrays = [getattr(layer, name) for layer, name in model.parameters()]
    optimizer.step()
    for (layer, name), old, grad, array in zip(model.parameters(), before, grads, arrays):
        now = getattr(layer, name)
        assert now is array
        assert now.dtype == np.float32
        np.testing.assert_allclose(now, old - np.float32(0.5) * grad, rtol=1e-5, atol=1e-7)


def test_learning_rate_zero_changes_nothing():
    """With learning rate 0, a step leaves all sixteen arrays exactly as they were."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 0.0)
    rng = np.random.default_rng(2)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    before = numbers(model)
    train_round(model, criterion, optimizer, ids, targets)
    for (layer, name), old in zip(model.parameters(), before):
        np.testing.assert_array_equal(getattr(layer, name), old)


def test_each_step_uses_the_newest_gradients():
    """With one optimizer made before two rounds on two batches, the second step subtracts the second round's gradient from the first step's result."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 0.5)
    rng = np.random.default_rng(3)
    ids_a, targets_a = rng.integers(0, 87, size=(4, 16)), rng.integers(0, 87, size=(4, 16))
    ids_b, targets_b = rng.integers(0, 87, size=(4, 16)), rng.integers(0, 87, size=(4, 16))
    train_round(model, criterion, optimizer, ids_a, targets_a)
    after_first = numbers(model)
    logits = model.forward(ids_b)
    criterion.forward(logits, targets_b)
    model.backward(criterion.backward())
    grads = [getattr(layer, name + "_grad").copy() for layer, name in model.parameters()]
    optimizer.step()
    for (layer, name), old, grad in zip(model.parameters(), after_first, grads):
        np.testing.assert_allclose(getattr(layer, name), old - 0.5 * grad, rtol=1e-5, atol=1e-7)


def test_changed_learning_rate_is_used_by_the_next_step():
    """After setting learning_rate to 0 between rounds, the second step changes nothing."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 0.1)
    rng = np.random.default_rng(4)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    train_round(model, criterion, optimizer, ids, targets)
    optimizer.learning_rate = 0
    assert optimizer.learning_rate == 0
    before = numbers(model)
    train_round(model, criterion, optimizer, ids, targets)
    for (layer, name), old in zip(model.parameters(), before):
        np.testing.assert_array_equal(getattr(layer, name), old)


def test_one_step_lowers_the_loss_on_the_same_batch():
    """One round with learning rate 1 gives a lower loss on the same batch than before the round."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 1.0)
    rng = np.random.default_rng(5)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    loss_before = loss_of(model, criterion, ids, targets)
    train_round(model, criterion, optimizer, ids, targets)
    loss_after = loss_of(model, criterion, ids, targets)
    assert loss_after < loss_before


def test_many_steps_halve_the_loss_and_stay_finite():
    """400 rounds with learning rate 0.3 on a small model bring the loss on one batch below half its start, with every number finite. The rate is small because many rounds on one tiny batch at rate 1 overshoot, and the numbers stop being finite."""
    model = GPT(Config(vocab_size=20, d_model=8), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 0.3)
    rng = np.random.default_rng(6)
    ids = rng.integers(0, 20, size=(2, 12))
    targets = rng.integers(0, 20, size=(2, 12))
    start = loss_of(model, criterion, ids, targets)
    for _ in range(400):
        train_round(model, criterion, optimizer, ids, targets)
    end = loss_of(model, criterion, ids, targets)
    assert end < start / 2
    for layer, name in model.parameters():
        assert np.isfinite(getattr(layer, name)).all()


def test_clip_grad_norm_caps_the_worked_example():
    """Two holders with gradients [3, 0] and [[0], [4]] have length 5. With cap 1 both shrink in place to length 1, the first call returns 5.0, and a second call returns 1.0 and changes nothing more."""
    w = types.SimpleNamespace(w=np.array([1.0, 2.0]), w_grad=np.array([3.0, 0.0]))
    v = types.SimpleNamespace(v=np.array([[1.0], [2.0]]), v_grad=np.array([[0.0], [4.0]]))
    w_grad_before = w.w_grad
    v_grad_before = v.v_grad
    result = clip_grad_norm([(w, "w"), (v, "v")], 1.0)
    assert result == 5.0
    assert w.w_grad is w_grad_before
    assert v.v_grad is v_grad_before
    np.testing.assert_allclose(w.w_grad, [0.6, 0.0], rtol=1e-6)
    np.testing.assert_allclose(v.v_grad, [[0.0], [0.8]], rtol=1e-6)
    again = clip_grad_norm([(w, "w"), (v, "v")], 1.0)
    assert abs(again - 1.0) < 1e-6
    np.testing.assert_allclose(w.w_grad, [0.6, 0.0], rtol=1e-6)
    np.testing.assert_allclose(v.v_grad, [[0.0], [0.8]], rtol=1e-6)


def test_clip_grad_norm_leaves_a_short_gradient_alone():
    """A gradient of length 0.5 under a cap of 1 is left exactly as it was, and the function returns 0.5."""
    holder = types.SimpleNamespace(w=np.array([1.0, 2.0]), w_grad=np.array([0.3, 0.4]))
    before = holder.w_grad.copy()
    result = clip_grad_norm([(holder, "w")], 1.0)
    assert abs(result - 0.5) < 1e-7
    np.testing.assert_array_equal(holder.w_grad, before)


def test_clip_grad_norm_leaves_a_gradient_exactly_at_the_cap_alone():
    """A gradient of length 5 under a cap of 5 is left exactly as it was, and the function returns 5.0."""
    holder = types.SimpleNamespace(w=np.array([1.0, 2.0]), w_grad=np.array([3.0, 4.0]))
    result = clip_grad_norm([(holder, "w")], 5.0)
    assert result == 5.0
    np.testing.assert_array_equal(holder.w_grad, [3.0, 4.0])


def test_clip_grad_norm_shortens_a_gradient_just_over_the_cap():
    """A gradient of length 1.5 under a cap of 1 is shortened to length 1: [0.9, 1.2] becomes [0.6, 0.8], and the function returns 1.5."""
    holder = types.SimpleNamespace(w=np.array([1.0, 2.0]), w_grad=np.array([0.9, 1.2]))
    result = clip_grad_norm([(holder, "w")], 1.0)
    assert abs(result - 1.5) < 1e-12
    np.testing.assert_allclose(holder.w_grad, [0.6, 0.8], rtol=1e-12)


def test_clip_grad_norm_keeps_the_direction():
    """Three random float64 gradients of different shapes, capped below their length: each one is its old value times the same factor, and the new length is the cap."""
    rng = np.random.default_rng(7)
    holders = [
        types.SimpleNamespace(p=np.zeros(3), p_grad=rng.normal(size=3)),
        types.SimpleNamespace(p=np.zeros((2, 4)), p_grad=rng.normal(size=(2, 4))),
        types.SimpleNamespace(p=np.zeros((5, 1, 2)), p_grad=rng.normal(size=(5, 1, 2))),
    ]
    pairs = [(holder, "p") for holder in holders]
    old = [holder.p_grad.copy() for holder in holders]
    length = np.sqrt(sum(float(np.sum(g ** 2)) for g in old))
    max_norm = 1.0
    assert max_norm < length
    result = clip_grad_norm(pairs, max_norm)
    factor = max_norm / length
    np.testing.assert_allclose(result, length, rtol=1e-12)
    for holder, g in zip(holders, old):
        np.testing.assert_allclose(holder.p_grad, g * factor, rtol=1e-12)
    new_length = np.sqrt(sum(float(np.sum(holder.p_grad ** 2)) for holder in holders))
    np.testing.assert_allclose(new_length, max_norm, rtol=1e-12)


def test_clip_grad_norm_keeps_float32_and_leaves_tables_alone():
    """On the real model after one round, a cap of 0.001 shrinks the gradients to that length. Every gradient stays float32 with its table's shape, and the tables themselves do not change."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    rng = np.random.default_rng(8)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    logits = model.forward(ids)
    criterion.forward(logits, targets)
    model.backward(criterion.backward())
    tables_before = numbers(model)
    result = clip_grad_norm(model.parameters(), 1e-3)
    assert result > 1e-3
    for (layer, name), table in zip(model.parameters(), tables_before):
        grad = getattr(layer, name + "_grad")
        assert grad.dtype == np.float32
        assert grad.shape == getattr(layer, name).shape
        np.testing.assert_array_equal(getattr(layer, name), table)
    new_length = np.sqrt(sum(
        float(np.sum(getattr(layer, name + "_grad").astype(np.float64) ** 2))
        for layer, name in model.parameters()
    ))
    np.testing.assert_allclose(new_length, 1e-3, rtol=1e-4)


def test_clip_grad_norm_on_zero_gradients_returns_zero():
    """All-zero gradients have length 0. The function returns 0.0, and the arrays stay all zeros with no NaN."""
    holder = types.SimpleNamespace(w=np.array([1.0, 2.0]), w_grad=np.zeros(2))
    result = clip_grad_norm([(holder, "w")], 1.0)
    assert result == 0.0
    np.testing.assert_array_equal(holder.w_grad, [0.0, 0.0])


def test_clip_grad_norm_with_infinite_cap_changes_nothing():
    """With max_norm infinity, a long gradient is left exactly as it was, whatever its length."""
    holder = types.SimpleNamespace(w=np.zeros(3), w_grad=np.array([30.0, -40.0, 100.0]))
    result = clip_grad_norm([(holder, "w")], float("inf"))
    assert result > 0
    np.testing.assert_array_equal(holder.w_grad, [30.0, -40.0, 100.0])


def test_capped_step_moves_the_tables_by_at_most_rate_times_cap():
    """On the real model after one round, clipping to 0.01 and then one step with rate 0.5 moves all tables together by at most 0.005 in length, and by more than 0."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    criterion = CrossEntropyLoss()
    rng = np.random.default_rng(9)
    ids = rng.integers(0, 87, size=(4, 16))
    targets = rng.integers(0, 87, size=(4, 16))
    logits = model.forward(ids)
    criterion.forward(logits, targets)
    model.backward(criterion.backward())
    before = numbers(model)
    clip_grad_norm(model.parameters(), 0.01)
    SGD(model.parameters(), 0.5).step()
    moved = np.sqrt(sum(
        float(np.sum((getattr(layer, name).astype(np.float64) - old.astype(np.float64)) ** 2))
        for (layer, name), old in zip(model.parameters(), before)
    ))
    assert 0 < moved <= 0.5 * 0.01 * (1 + 1e-4)
