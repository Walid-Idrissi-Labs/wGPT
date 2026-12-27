"""Tests for CrossEntropyLoss: uniform scores, a hand case, a reference loop, extremes, shifts, monotonicity, and batch shape."""

import math

import numpy as np

from wgpt.loss import CrossEntropyLoss


def test_equal_scores_give_ln_v():
    """Equal scores over V = 87 give ln 87 for any targets, and the result is a single number."""
    logits = np.zeros((2, 5, 87))
    targets = np.random.default_rng(0).integers(0, 87, size=(2, 5)).astype(np.uint16)
    loss = CrossEntropyLoss().forward(logits, targets)
    assert np.ndim(loss) == 0
    np.testing.assert_allclose(loss, math.log(87), rtol=1e-10)


def test_hand_worked_case():
    """Probabilities 0.5, 0.25, 0.25 at two positions with targets 0 and 1 give (ln 2 + ln 4) / 2."""
    row = np.log([0.5, 0.25, 0.25])
    logits = np.stack([row, row])
    targets = np.array([0, 1], dtype=np.uint16)
    loss = CrossEntropyLoss().forward(logits, targets)
    np.testing.assert_allclose(loss, (math.log(2) + math.log(4)) / 2, rtol=1e-10)


def test_matches_plain_python_loop():
    """For random (3, 4, 7) scores in float32 and float64, the loss equals a loop of math.exp and math.log."""
    rng = np.random.default_rng(5)
    base = rng.standard_normal((3, 4, 7))
    targets = rng.integers(0, 7, size=(3, 4)).astype(np.uint16)
    for dtype, rtol in [(np.float32, 1e-5), (np.float64, 1e-10)]:
        logits = base.astype(dtype)
        total = 0.0
        for i in range(3):
            for j in range(4):
                row = [float(v) for v in logits[i, j]]
                p = math.exp(row[targets[i, j]]) / sum(math.exp(v) for v in row)
                total += -math.log(p)
        expected = total / 12
        loss = CrossEntropyLoss().forward(logits, targets)
        np.testing.assert_allclose(loss, expected, rtol=rtol)


def test_sure_and_right_is_near_zero():
    """A score of 50 on the right token and 0 elsewhere gives a loss below 1e-6, and never below 0."""
    targets = np.array([0, 1, 2, 3, 4, 0], dtype=np.uint16)
    logits = np.zeros((6, 5))
    logits[np.arange(6), targets] = 50.0
    loss = CrossEntropyLoss().forward(logits, targets)
    assert loss < 1e-6
    assert loss >= 0


def test_sure_and_wrong_stays_exact_and_finite():
    """Float32 scores [200, 0] and [1000, 0] with target 1 give 200 and 1000, with no overflow or NaN."""
    targets = np.array([1], dtype=np.uint16)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        loss_200 = CrossEntropyLoss().forward(np.array([[200.0, 0.0]], dtype=np.float32), targets)
        loss_1000 = CrossEntropyLoss().forward(np.array([[1000.0, 0.0]], dtype=np.float32), targets)
    assert np.isfinite(loss_200) and np.isfinite(loss_1000)
    np.testing.assert_allclose(loss_200, 200.0, rtol=1e-5)
    np.testing.assert_allclose(loss_1000, 1000.0, rtol=1e-5)


def test_adding_a_constant_per_position_changes_nothing():
    """Adding a different constant to all scores of each position gives the same loss."""
    rng = np.random.default_rng(6)
    logits = rng.standard_normal((2, 5, 87))
    targets = rng.integers(0, 87, size=(2, 5)).astype(np.uint16)
    shift = rng.standard_normal((2, 5, 1)) * 10
    loss = CrossEntropyLoss().forward(logits, targets)
    np.testing.assert_allclose(CrossEntropyLoss().forward(logits + shift, targets), loss, rtol=1e-10)


def test_loss_moves_with_the_right_and_wrong_scores():
    """Raising the right token's score lowers the loss; raising a wrong token's score raises it."""
    rng = np.random.default_rng(7)
    logits = rng.standard_normal((4, 6))
    targets = rng.integers(0, 6, size=4).astype(np.uint16)
    rows = np.arange(4)
    wrong = (targets + 1) % 6
    base = CrossEntropyLoss().forward(logits, targets)
    more_right = logits.copy()
    more_right[rows, targets] += 1.0
    more_wrong = logits.copy()
    more_wrong[rows, wrong] += 1.0
    assert CrossEntropyLoss().forward(more_right, targets) < base
    assert CrossEntropyLoss().forward(more_wrong, targets) > base


def test_unbatched_matches_batch_of_one_and_inputs_are_unchanged():
    """Logits (T, V) and targets (T,) give the same loss as a batch of one, and the inputs are not modified."""
    rng = np.random.default_rng(8)
    logits = rng.standard_normal((5, 11))
    targets = rng.integers(0, 11, size=5).astype(np.uint16)
    logits_before = logits.copy()
    targets_before = targets.copy()
    loss = CrossEntropyLoss().forward(logits, targets)
    loss_batch = CrossEntropyLoss().forward(logits[None], targets[None])
    np.testing.assert_allclose(loss, loss_batch, rtol=1e-10)
    np.testing.assert_array_equal(logits, logits_before)
    np.testing.assert_array_equal(targets, targets_before)
