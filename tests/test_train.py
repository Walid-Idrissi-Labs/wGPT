"""Tests for train: random batches of text, the average loss over a text, the training loop on a repeating pattern, float32 numbers, and the settings."""

import math
import numbers
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import train
from wgpt.loss import CrossEntropyLoss
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD

PROJECT = Path(__file__).resolve().parent.parent


def make_model():
    """A small untrained model with 8 tokens."""
    return GPT(Config(vocab_size=8), np.random.default_rng(0))


def pattern_text():
    """A text with a clear repeating pattern, 5,000 tokens long."""
    return np.tile(np.array([2, 3, 4, 5, 6], dtype=np.uint16), 1000)


def numbers_of(model):
    """Copies of the tables of numbers in the model."""
    return [getattr(layer, name).copy() for layer, name in model.parameters()]


def test_batch_has_the_asked_shape_and_dtype():
    """get_batch gives x and y of shape (batch_size, context), both with the dtype of the ids."""
    ids = np.arange(100, dtype=np.uint16)
    x, y = train.get_batch(ids, 4, 8, np.random.default_rng(0))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert x.dtype == np.uint16 and y.dtype == np.uint16


def test_targets_are_inputs_moved_one_token_on():
    """With ids = arange, each row of y is the matching row of x plus one, and y[:, :-1] equals x[:, 1:]."""
    ids = np.arange(100)
    x, y = train.get_batch(ids, 16, 10, np.random.default_rng(1))
    np.testing.assert_array_equal(y, x + 1)
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])


def test_each_row_is_one_unbroken_piece_of_the_text():
    """Every row of x is context tokens in a row, with no gaps, and y matches the same piece."""
    ids = np.arange(300)
    x, y = train.get_batch(ids, 20, 12, np.random.default_rng(2))
    assert (np.diff(x, axis=1) == 1).all()
    assert (np.diff(y, axis=1) == 1).all()


def test_start_points_stay_inside_the_text():
    """Over many draws, every start is between 0 and n - context - 1, and never past the end."""
    n, context = 50, 10
    ids = np.arange(n)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, y = train.get_batch(ids, 200, context, rng)
        starts = x[:, 0]
        assert starts.min() >= 0 and starts.max() <= n - context - 1
        assert y.max() <= n - 1


def test_first_and_last_start_both_occur():
    """Over many draws, start 0 and start n - context - 1 both show up."""
    n, context = 50, 10
    ids = np.arange(n)
    rng = np.random.default_rng(4)
    seen = set()
    for _ in range(20):
        x, _ = train.get_batch(ids, 200, context, rng)
        seen.update(x[:, 0].tolist())
    assert 0 in seen
    assert n - context - 1 in seen


def test_rows_in_one_batch_are_drawn_independently():
    """In a batch of 200 rows over about 1,000 places, most starts are different from each other."""
    ids = np.arange(1000)
    x, _ = train.get_batch(ids, 200, 5, np.random.default_rng(5))
    assert len(set(x[:, 0].tolist())) > 150


def test_text_of_exactly_context_plus_one_gives_the_whole_text_every_row():
    """With n = context + 1, every row of x is ids[:-1] and every row of y is ids[1:]."""
    ids = np.arange(11)
    x, y = train.get_batch(ids, 6, 10, np.random.default_rng(6))
    for row in x:
        np.testing.assert_array_equal(row, ids[:-1])
    for row in y:
        np.testing.assert_array_equal(row, ids[1:])


def test_same_seed_gives_the_same_batch():
    """Two generators with the same seed give identical x and y."""
    ids = np.arange(200)
    x_a, y_a = train.get_batch(ids, 8, 16, np.random.default_rng(7))
    x_b, y_b = train.get_batch(ids, 8, 16, np.random.default_rng(7))
    np.testing.assert_array_equal(x_a, x_b)
    np.testing.assert_array_equal(y_a, y_b)


def test_two_calls_on_one_generator_give_different_batches():
    """Two calls in a row on one generator give batches that differ."""
    ids = np.arange(200)
    rng = np.random.default_rng(8)
    x_a, _ = train.get_batch(ids, 8, 16, rng)
    x_b, _ = train.get_batch(ids, 8, 16, rng)
    assert not np.array_equal(x_a, x_b)


def test_get_batch_does_not_change_ids():
    """After a call, ids holds the same numbers as before."""
    ids = np.arange(200, dtype=np.uint16)
    before = ids.copy()
    train.get_batch(ids, 8, 16, np.random.default_rng(9))
    np.testing.assert_array_equal(ids, before)


def test_returned_arrays_are_copies_of_ids():
    """Writing into the returned x and y does not change ids."""
    ids = np.arange(200, dtype=np.uint16)
    before = ids.copy()
    x, y = train.get_batch(ids, 8, 16, np.random.default_rng(10))
    x[:] = 0
    y[:] = 0
    np.testing.assert_array_equal(ids, before)


def test_read_only_memmap_works_and_gives_normal_arrays(tmp_path):
    """A read-only uint16 memmap gives uint16 batches with the right shape and pattern, and the file is not changed."""
    path = tmp_path / "ids.bin"
    np.arange(500, dtype=np.uint16).tofile(path)
    mapped = np.memmap(path, dtype=np.uint16, mode="r")
    x, y = train.get_batch(mapped, 4, 8, np.random.default_rng(11))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert x.dtype == np.uint16 and y.dtype == np.uint16
    np.testing.assert_array_equal(y, x + 1)
    x[0, 0] = 7
    np.testing.assert_array_equal(mapped, np.arange(500, dtype=np.uint16))


def test_evaluate_returns_a_plain_float():
    """evaluate gives a Python float, not a numpy number or an array."""
    text = np.random.default_rng(12).integers(0, 8, size=1500)
    result = train.evaluate(make_model(), text, tokens=1000, run=100)
    assert type(result) is float


def test_evaluate_ignores_tokens_after_the_limit_but_not_the_last_target():
    """Changing tokens after index tokens does not change the result; changing index tokens does."""
    text = np.random.default_rng(13).integers(0, 8, size=1500)
    model = make_model()
    base = train.evaluate(model, text, tokens=1000, run=100)
    later = text.copy()
    later[1001:] = (later[1001:] + 3) % 8
    assert train.evaluate(model, later, tokens=1000, run=100) == base
    last = text.copy()
    last[1000] = (last[1000] + 1) % 8
    assert train.evaluate(model, last, tokens=1000, run=100) != base


def test_evaluate_is_the_average_over_pieces_each_read_alone():
    """With attention made strong, evaluate is the average of the piece losses, each piece read alone, and pieces of 50 give a different number."""
    text = np.random.default_rng(14).integers(0, 8, size=1500)
    model = make_model()
    for layer in (model.attention.query, model.attention.key, model.attention.value, model.attention.out):
        layer.weight *= 50
    losses = []
    for i in range(0, 1000, 100):
        losses.append(CrossEntropyLoss().forward(model.forward(text[None, i:i + 100]), text[None, i + 1:i + 101]))
    expected = np.mean(losses)
    result = train.evaluate(model, text, tokens=1000, run=100)
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert abs(train.evaluate(model, text, tokens=1000, run=50) - expected) > 1e-4


def test_evaluate_looks_at_the_first_200_000_tokens_unless_told_otherwise():
    """Left to itself, evaluate reads 1,563 pieces of 128 tokens, and the token at index 200,064 is the last one that counts."""
    text = np.random.default_rng(19).integers(0, 7, size=200_200)      # token 7 never comes
    model = make_model()
    model.unembedding.bias[7] = -30                                    # so the model is very surprised when it does
    base = train.evaluate(model, text)
    assert base == train.evaluate(model, text, tokens=200_000, run=train.CONTEXT)
    later = text.copy()
    later[200_065:] = 7
    assert train.evaluate(model, later) == base
    last = text.copy()
    last[200_064] = 7
    assert train.evaluate(model, last) > base + 1e-5


def test_evaluate_changes_neither_the_model_nor_ids():
    """After evaluate, the tables and the text hold the same numbers as before."""
    text = np.random.default_rng(15).integers(0, 8, size=1500)
    text_before = text.copy()
    model = make_model()
    tables_before = numbers_of(model)
    train.evaluate(model, text, tokens=1000, run=100)
    np.testing.assert_array_equal(text, text_before)
    for (layer, name), old in zip(model.parameters(), tables_before):
        np.testing.assert_array_equal(getattr(layer, name), old)


def test_untrained_model_scores_near_log_of_vocab_size():
    """An untrained model with 8 tokens scores within 0.3 of ln(8)."""
    text = np.random.default_rng(16).integers(0, 8, size=1500)
    result = train.evaluate(make_model(), text, tokens=1000, run=100)
    assert abs(result - math.log(8)) < 0.3


def test_training_on_the_pattern_drops_the_loss_below_0_1():
    """300 rounds of batch 16 with context 32 and rate 1 take the held-out score from about ln(8) to below 0.1."""
    text = pattern_text()
    model = make_model()
    loss = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 1.0)
    rng = np.random.default_rng(17)
    start = train.evaluate(model, text, tokens=1000, run=100)
    assert abs(start - math.log(8)) < 0.3
    for _ in range(300):
        x, y = train.get_batch(text, 16, 32, rng)
        loss.forward(model.forward(x), y)
        model.backward(loss.backward())
        optimizer.step()
    assert train.evaluate(model, text, tokens=1000, run=100) < 0.1


def test_training_stays_in_float32():
    """After a few rounds, logits, the loss gradient, the tables and their gradients are all float32."""
    text = pattern_text()
    model = make_model()
    loss = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), 1.0)
    rng = np.random.default_rng(18)
    for _ in range(3):
        x, y = train.get_batch(text, 16, 32, rng)
        logits = model.forward(x)
        loss.forward(logits, y)
        grad = loss.backward()
        model.backward(grad)
        optimizer.step()
    assert logits.dtype == np.float32
    assert grad.dtype == np.float32
    for layer, name in model.parameters():
        assert getattr(layer, name).dtype == np.float32
        assert getattr(layer, name + "_grad").dtype == np.float32


def test_moments_are_whole_steps_strictly_increasing_from_zero():
    """train.MOMENTS is a tuple of whole numbers, strictly increasing, starting at 0."""
    moments = train.MOMENTS
    assert isinstance(moments, tuple)
    assert all(isinstance(step, numbers.Integral) for step in moments)
    assert moments[0] == 0
    assert all(a < b for a, b in zip(moments, moments[1:]))


def test_batch_size_context_and_learning_rate_are_positive():
    """BATCH_SIZE and CONTEXT are positive whole numbers, and LEARNING_RATE is a positive number."""
    assert isinstance(train.BATCH_SIZE, numbers.Integral) and train.BATCH_SIZE > 0
    assert isinstance(train.CONTEXT, numbers.Integral) and train.CONTEXT > 0
    assert isinstance(train.LEARNING_RATE, numbers.Real) and train.LEARNING_RATE > 0


def test_importing_train_prints_nothing():
    """Importing train in a fresh Python process prints nothing and gives no errors."""
    result = subprocess.run(
        [sys.executable, "-c", "import train"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""


def fake_sysctl(answers, calls=None):
    """A stand-in for subprocess.run that answers each sysctl name from a dict."""
    def fake(args, **kwargs):
        if calls is not None:
            calls.append((args, kwargs))
        return SimpleNamespace(stdout=answers[args[-1]])
    return fake


def mac_answers(gauge, pressure):
    """The two sysctl answers for a Mac with this gauge and this pressure level."""
    return {
        "kern.memorystatus_level": f"{gauge}\n",
        "kern.memorystatus_vm_pressure_level": f"{pressure}\n",
    }


def test_memory_gauge_is_100_off_macos_and_runs_no_command(monkeypatch):
    """Off macOS, memory_gauge returns 100 and never runs a command."""
    monkeypatch.setattr(sys, "platform", "linux")

    def must_not_run(args, **kwargs):
        raise AssertionError("no command should run off macOS")

    monkeypatch.setattr(train.subprocess, "run", must_not_run)
    assert train.memory_gauge() == 100


def test_memory_gauge_gives_the_gauge_as_an_int_on_macos(monkeypatch):
    """On macOS with pressure level 1, memory_gauge gives the gauge number as a plain int."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(train.subprocess, "run", fake_sysctl(mac_answers(53, 1)))
    result = train.memory_gauge()
    assert result == 53 and type(result) is int


def test_memory_gauge_asks_sysctl_for_both_names_on_macos(monkeypatch):
    """memory_gauge runs sysctl -n once for each name, with captured text output."""
    monkeypatch.setattr(sys, "platform", "darwin")
    calls = []
    monkeypatch.setattr(train.subprocess, "run", fake_sysctl(mac_answers(53, 1), calls))
    train.memory_gauge()
    asked = sorted(args for args, _ in calls)
    assert asked == sorted([
        ["sysctl", "-n", "kern.memorystatus_level"],
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
    ])
    for _, kwargs in calls:
        assert kwargs == {"capture_output": True, "text": True}


def test_memory_gauge_is_0_when_the_pressure_is_2_or_4(monkeypatch):
    """On macOS, pressure levels 2 and 4 mean short of memory, so memory_gauge gives 0 whatever the gauge says."""
    monkeypatch.setattr(sys, "platform", "darwin")
    for pressure in (2, 4):
        monkeypatch.setattr(train.subprocess, "run", fake_sysctl(mac_answers(90, pressure)))
        assert train.memory_gauge() == 0


def test_check_memory_passes_with_gauge_52(monkeypatch):
    """With the usual settings (4 heads) and a Config of vocab 87, a gauge of 52 is enough, so check_memory returns None."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 52)
    assert train.check_memory(Config(vocab_size=87)) is None


def test_check_memory_refuses_four_heads_with_gauge_51(monkeypatch):
    """With the usual settings (4 heads) and a Config of vocab 87, a gauge of 51 is too low, and the message starts with 'not started'."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 51)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87))
    assert info.value.code.startswith("not started")


def test_check_memory_refuses_with_gauge_50_and_says_not_started(monkeypatch):
    """With the usual settings and a Config of vocab 87, a gauge of 50 is too low, and the message starts with 'not started'."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 50)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87))
    assert isinstance(info.value.code, str)
    assert info.value.code.startswith("not started")


def test_check_memory_with_one_head_passes_with_gauge_51(monkeypatch):
    """With 1 head and a Config of vocab 87, a gauge of 51 is enough and a gauge of 50 is too low."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 51)
    assert train.check_memory(Config(vocab_size=87, n_head=1)) is None
    monkeypatch.setattr(train, "memory_gauge", lambda: 50)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87, n_head=1))
    assert info.value.code.startswith("not started")


def test_check_memory_refuses_when_the_gauge_is_0(monkeypatch):
    """A gauge of 0 means the machine is short of memory, so a small run is still refused."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 0)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=8))
    assert info.value.code.startswith("not started")


def test_check_memory_refuses_a_run_too_big_even_with_gauge_100(monkeypatch):
    """With BATCH_SIZE 4096 and a Config of vocab 87 the run is too big, so it is refused even when the gauge is 100."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 100)
    monkeypatch.setattr(train, "BATCH_SIZE", 4096)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87))
    assert info.value.code.startswith("not started")


def usual_sizes_with_gauge_100(monkeypatch):
    """Patch the gauge to 100, BATCH_SIZE to 64 and CONTEXT to 128."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 100)
    monkeypatch.setattr(train, "BATCH_SIZE", 64)
    monkeypatch.setattr(train, "CONTEXT", 128)


def test_check_memory_says_how_much_the_run_would_take(monkeypatch):
    """With the usual sizes and a gauge of 0 every run is refused, and the message gives the size of the run in GB."""
    usual_sizes_with_gauge_100(monkeypatch)
    monkeypatch.setattr(train, "memory_gauge", lambda: 0)
    for n_head, size in [(1, "0.16"), (2, "0.17"), (4, "0.19"), (8, "0.22"), (16, "0.28")]:
        with pytest.raises(SystemExit) as info:
            train.check_memory(Config(vocab_size=87, n_head=n_head))
        assert info.value.code == f"not started: the run would take {size} GB and the memory gauge reads 0"


def test_check_memory_counts_the_mlp_neurons_when_they_are_the_widest(monkeypatch):
    """With gauge 100, the usual sizes and one head, d_model 236 passes and d_model 237 is refused, because the MLP neurons are then the widest."""
    usual_sizes_with_gauge_100(monkeypatch)
    assert train.check_memory(Config(vocab_size=8, d_model=236, n_head=1)) is None
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=8, d_model=237, n_head=1))
    assert info.value.code.startswith("not started")


def test_check_memory_counts_the_vocabulary_when_it_is_the_widest(monkeypatch):
    """With gauge 100, the usual sizes and one head, a vocabulary of 946 passes and 947 is refused, because the vocabulary is then the widest."""
    usual_sizes_with_gauge_100(monkeypatch)
    assert train.check_memory(Config(vocab_size=946, d_model=64, n_head=1)) is None
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=947, d_model=64, n_head=1))
    assert info.value.code.startswith("not started")


def test_check_memory_counts_the_shares_of_every_head(monkeypatch):
    """With gauge 100 and the usual sizes, 32 heads pass and 64 heads are refused, because the shares of all heads side by side grow with the head count."""
    usual_sizes_with_gauge_100(monkeypatch)
    assert train.check_memory(Config(vocab_size=87, n_head=32)) is None
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87, n_head=64))
    assert info.value.code.startswith("not started")


def test_check_memory_counts_heads_times_context(monkeypatch):
    """With gauge 100 and batch 64, a context of 302 passes and 303 is refused for 4 heads, and a context of 303 passes for 1 head."""
    usual_sizes_with_gauge_100(monkeypatch)
    monkeypatch.setattr(train, "CONTEXT", 302)
    assert train.check_memory(Config(vocab_size=8, d_model=64, n_head=4)) is None
    monkeypatch.setattr(train, "CONTEXT", 303)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=8, d_model=64, n_head=4))
    assert info.value.code.startswith("not started")
    assert train.check_memory(Config(vocab_size=8, d_model=64, n_head=1)) is None


def test_check_memory_lets_eight_and_sixteen_heads_start(monkeypatch):
    """With a gauge of 52, 8 heads and 16 heads pass, and with a gauge of 51 both are refused with 'not started'."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 52)
    assert train.check_memory(Config(vocab_size=87, n_head=8)) is None
    assert train.check_memory(Config(vocab_size=87, n_head=16)) is None
    monkeypatch.setattr(train, "memory_gauge", lambda: 51)
    for n_head in (8, 16):
        with pytest.raises(SystemExit) as info:
            train.check_memory(Config(vocab_size=87, n_head=n_head))
        assert info.value.code.startswith("not started")


def test_check_memory_needs_more_room_for_more_heads(monkeypatch):
    """With 32 heads a gauge of 52 is refused and 53 passes, and with 4 heads a gauge of 52 passes."""
    monkeypatch.setattr(train, "memory_gauge", lambda: 52)
    with pytest.raises(SystemExit) as info:
        train.check_memory(Config(vocab_size=87, n_head=32))
    assert info.value.code.startswith("not started")
    monkeypatch.setattr(train, "memory_gauge", lambda: 53)
    assert train.check_memory(Config(vocab_size=87, n_head=32)) is None
    monkeypatch.setattr(train, "memory_gauge", lambda: 52)
    assert train.check_memory(Config(vocab_size=87, n_head=4)) is None


def test_n_head_is_four():
    """train.N_HEAD is the whole number 4, and 64 divides evenly by it."""
    assert isinstance(train.N_HEAD, int)
    assert train.N_HEAD == 4
    assert 64 % train.N_HEAD == 0


def test_run_name_and_checkpoints_folder_have_the_agreed_values():
    """RUN is 'heads-' followed by N_HEAD, a non-empty string with no slash, and CHECKPOINTS is the folder Path('checkpoints'). Each kept run has its own name, so a new one does not write over an older one."""
    assert isinstance(train.RUN, str) and train.RUN
    assert train.RUN == f"heads-{train.N_HEAD}"
    assert "/" not in train.RUN
    assert train.CHECKPOINTS == Path("checkpoints")


def test_max_run_gb_is_half_a_gigabyte_and_seed_is_zero():
    """MAX_RUN_GB is 0.5 and SEED is 0."""
    assert train.MAX_RUN_GB == 0.5
    assert train.SEED == 0


def test_max_norm_is_one():
    """MAX_NORM, the cap on the length of a step, is 1.0."""
    assert train.MAX_NORM == 1.0


def short_fit(monkeypatch, moments=(0, 3, 7), gauge=60):
    """Patch the settings to a short run, with memory_gauge always giving this number."""
    monkeypatch.setattr(train, "MOMENTS", moments)
    monkeypatch.setattr(train, "BATCH_SIZE", 8)
    monkeypatch.setattr(train, "CONTEXT", 16)
    monkeypatch.setattr(train, "memory_gauge", lambda: gauge)


def long_texts():
    """Two texts of more than 200,000 tokens each: one to train on, one to check on."""
    train_ids = np.tile(np.array([2, 3, 4, 5, 6], dtype=np.uint16), 40_020)
    valid_ids = np.tile(np.array([3, 4, 5, 6, 7], dtype=np.uint16), 40_020)
    return train_ids, valid_ids


def set_tables(model, tables):
    """Write the given copies of the tables into the model, in place."""
    for (layer, name), table in zip(model.parameters(), tables):
        getattr(layer, name)[...] = table


def test_fit_gives_one_row_per_moment_with_the_moment_as_steps(monkeypatch):
    """fit returns one row per entry of MOMENTS; each row starts with the step count, then two losses and the tables."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    model = make_model()
    rows = train.fit(model, train_ids, valid_ids, np.random.default_rng(20))
    assert [row[0] for row in rows] == [0, 3, 7]
    assert all(len(row) == 3 + len(numbers_of(model)) for row in rows)


def test_fit_first_row_holds_the_model_before_training(monkeypatch):
    """The moment 0 row has the starting tables and the losses of the untouched model."""
    short_fit(monkeypatch, moments=(0, 3))
    train_ids, valid_ids = long_texts()
    start = make_model()
    expected_tables = numbers_of(start)
    expected_train = train.evaluate(start, train_ids)
    expected_valid = train.evaluate(start, valid_ids)
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(22))
    assert rows[0][1] == expected_train
    assert rows[0][2] == expected_valid
    for kept, expected in zip(rows[0][3:], expected_tables):
        np.testing.assert_array_equal(kept, expected)


def test_fit_last_row_holds_the_model_after_training(monkeypatch):
    """The last row has the tables the model has when fit returns, and a valid loss that matches them."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    model = make_model()
    rows = train.fit(model, train_ids, valid_ids, np.random.default_rng(23))
    for kept, now in zip(rows[-1][3:], numbers_of(model)):
        np.testing.assert_array_equal(kept, now)
    assert rows[-1][2] == train.evaluate(model, valid_ids)


def test_fit_losses_match_the_tables_kept_at_that_moment(monkeypatch):
    """The losses in the middle row are the losses of a model set to the tables kept in that row."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(24))
    copy = make_model()
    set_tables(copy, rows[1][3:])
    assert rows[1][1] == train.evaluate(copy, train_ids)
    assert rows[1][2] == train.evaluate(copy, valid_ids)


def test_fit_kept_tables_are_copies_not_views(monkeypatch):
    """Writing into a kept table does not change the model, and the moment 0 tables differ from the last ones."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    model = make_model()
    rows = train.fit(model, train_ids, valid_ids, np.random.default_rng(26))
    assert not np.array_equal(rows[0][3], rows[-1][3])
    before = numbers_of(model)
    rows[-1][3][...] = 0
    for now, old in zip(numbers_of(model), before):
        np.testing.assert_array_equal(now, old)


def test_fit_with_learning_rate_0_never_moves_the_tables(monkeypatch):
    """With LEARNING_RATE 0, every kept row holds the same tables as the start."""
    short_fit(monkeypatch)
    monkeypatch.setattr(train, "LEARNING_RATE", 0)
    train_ids, valid_ids = long_texts()
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(27))
    for row in rows[1:]:
        for kept, first in zip(row[3:], rows[0][3:]):
            np.testing.assert_array_equal(kept, first)


def test_fit_with_the_same_seed_gives_the_same_result(monkeypatch):
    """Two runs from the same starting model and the same seed give the same losses and tables."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    first = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(28))
    second = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(28))
    for row_a, row_b in zip(first, second):
        assert row_a[:3] == row_b[:3]
        for table_a, table_b in zip(row_a[3:], row_b[3:]):
            np.testing.assert_array_equal(table_a, table_b)


def test_fit_asks_for_one_batch_per_step_with_the_module_settings(monkeypatch):
    """fit calls get_batch once per step, 7 times for MOMENTS (0, 3, 7), with BATCH_SIZE and CONTEXT from the module."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    calls = []
    original = train.get_batch

    def recording(ids, batch_size, context, rng):
        calls.append((ids is train_ids, batch_size, context))
        return original(ids, batch_size, context, rng)

    monkeypatch.setattr(train, "get_batch", recording)
    train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(29))
    assert len(calls) == 7
    assert all(same and size == 8 and context == 16 for same, size, context in calls)


def test_fit_asks_the_gauge_only_at_every_250th_step(monkeypatch):
    """With MOMENTS (0, 600) and a gauge of 60, the gauge is asked exactly twice: at steps 250 and 500."""
    short_fit(monkeypatch, moments=(0, 600))
    asked = []

    def gauge():
        asked.append(1)
        return 60

    monkeypatch.setattr(train, "memory_gauge", gauge)
    train_ids, valid_ids = long_texts()
    train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(30))
    assert len(asked) == 2


def test_fit_stops_at_step_250_when_the_gauge_is_below_46(monkeypatch):
    """If the gauge is 45 at step 250, fit raises SystemExit with a message that starts with 'stopped after 250 steps'."""
    short_fit(monkeypatch, moments=(0, 600), gauge=45)
    train_ids, valid_ids = long_texts()
    with pytest.raises(SystemExit) as info:
        train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(32))
    assert isinstance(info.value.code, str)
    assert info.value.code.startswith("stopped after 250 steps")


def test_fit_goes_on_when_the_gauge_is_46(monkeypatch):
    """A gauge of 46 is enough at step 250, so fit finishes and returns one row per moment."""
    short_fit(monkeypatch, moments=(0, 600), gauge=46)
    train_ids, valid_ids = long_texts()
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(33))
    assert len(rows) == 2


def test_fit_prints_a_header_and_one_line_per_moment(monkeypatch, capsys):
    """fit prints one header line, then one line for each moment."""
    short_fit(monkeypatch)
    train_ids, valid_ids = long_texts()
    train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(34))
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 + 3


def move_length(row_a, row_b):
    """The length of the change in all the tables between two rows of fit."""
    total = 0.0
    for a, b in zip(row_a[3:], row_b[3:]):
        total += float(np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.sqrt(total)


def test_fit_caps_the_length_of_every_step(monkeypatch):
    """With rate 1.0 and MAX_NORM 1e-3, one step moves the tables by at most 1e-3, and five steps by at most 5e-3."""
    short_fit(monkeypatch, moments=(0, 1, 5))
    monkeypatch.setattr(train, "LEARNING_RATE", 1.0)
    monkeypatch.setattr(train, "MAX_NORM", 1e-3)
    train_ids, valid_ids = long_texts()
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(40))
    allowance = 1 + 1e-3
    assert 0 < move_length(rows[0], rows[1]) <= 1.0 * 1e-3 * allowance
    assert 0 < move_length(rows[0], rows[2]) <= 5 * 1e-3 * allowance


def test_fit_without_a_cap_takes_longer_steps(monkeypatch):
    """With MAX_NORM infinity and the same seed, the first step moves the tables by more than 1e-3."""
    short_fit(monkeypatch, moments=(0, 1, 5))
    monkeypatch.setattr(train, "LEARNING_RATE", 1.0)
    monkeypatch.setattr(train, "MAX_NORM", float("inf"))
    train_ids, valid_ids = long_texts()
    rows = train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(40))
    assert move_length(rows[0], rows[1]) > 1e-3


def test_fit_calls_the_cap_once_per_step_with_max_norm(monkeypatch):
    """fit calls clip_grad_norm once per step, 5 times for MOMENTS (0, 1, 5), each time with MAX_NORM as set."""
    short_fit(monkeypatch, moments=(0, 1, 5))
    monkeypatch.setattr(train, "MAX_NORM", 0.37)
    seen = []

    def recorder(parameters, max_norm):
        """Record max_norm, check every pair has its gradient array, and change nothing."""
        for layer, name in parameters:
            assert isinstance(getattr(layer, name + "_grad"), np.ndarray)
        seen.append(max_norm)
        return 0.0

    monkeypatch.setattr(train, "clip_grad_norm", recorder)
    train_ids, valid_ids = long_texts()
    train.fit(make_model(), train_ids, valid_ids, np.random.default_rng(42))
    assert seen == [0.37] * 5
