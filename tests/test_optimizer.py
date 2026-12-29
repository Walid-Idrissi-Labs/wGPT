"""Tests for SGD: the parameter list, in-place steps on plain and real arrays, learning rate 0, newest gradients, and downhill training."""

import types

import numpy as np

from wgpt.loss import CrossEntropyLoss
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD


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
    """Copies of the fifteen arrays the optimizer is meant to move."""
    return [getattr(layer, name).copy() for layer, name in model.parameters()]


def test_parameters_lists_fifteen_pairs_in_order():
    """model.parameters() gives exactly fifteen pairs: embedding weight, attention query, key, value and out weight and bias, MLP hidden weight and bias, MLP out weight and bias, unembedding weight and bias, in that order."""
    model = GPT(Config(vocab_size=87, d_model=16), np.random.default_rng(0))
    pairs = model.parameters()
    assert len(pairs) == 15
    expected = [
        (model.embedding, "weight"),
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
    """After one round with rate 0.5, each of the fifteen float32 arrays is its old value minus 0.5 times its gradient, in the same object."""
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
    """With learning rate 0, a step leaves all fifteen arrays exactly as they were."""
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
