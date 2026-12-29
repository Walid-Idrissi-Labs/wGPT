"""Tests for attention: its four tables and starting numbers, the shares it takes, the causal mask, the result, and the dtypes."""

import math

import numpy as np

from wgpt.attention import Attention
from wgpt.linear import Linear

D = 64


def sharpen(layer):
    """Scale the query and key tables by 8 so the scores spread out and the shares differ clearly."""
    layer.query.weight *= 8
    layer.key.weight *= 8


def project(vec, table, bias):
    """One vector times a table of shape (n_in, n_out) plus the bias, summed one product at a time in plain loops."""
    result = []
    for j in range(table.shape[1]):
        total = bias[j]
        for i in range(len(vec)):
            total += vec[i] * table[i, j]
        result.append(total)
    return result


def test_four_linear_layers_drawn_in_order_from_one_rng():
    """query, key, value and out are Linear layers whose tables equal four Linear(64, 64) drawn one after another from one fresh rng."""
    layer = Attention(D, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    for part in (layer.query, layer.key, layer.value, layer.out):
        assert isinstance(part, Linear)
        want = Linear(D, D, rng)
        np.testing.assert_array_equal(part.weight, want.weight)
        np.testing.assert_array_equal(part.bias, want.bias)


def test_starting_shapes_dtypes_zero_biases_and_count():
    """Each of the four layers has a (64, 64) float32 weight and a (64,) float32 zero bias, 16,640 numbers in all."""
    layer = Attention(D, np.random.default_rng(0))
    count = 0
    for part in (layer.query, layer.key, layer.value, layer.out):
        assert part.weight.shape == (D, D)
        assert part.bias.shape == (D,)
        assert part.weight.dtype == np.float32
        assert part.bias.dtype == np.float32
        assert np.all(part.bias == 0)
        count += part.weight.size + part.bias.size
    assert count == 16640


def test_result_and_shares_have_the_shapes_and_float32_dtype():
    """For a (2, 5, 64) float32 input, the result is (2, 5, 64) float32 and the shares are (2, 5, 5) float32."""
    layer = Attention(D, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x)
    assert result.shape == (2, 5, D)
    assert result.dtype == np.float32
    assert layer.shares.shape == (2, 5, 5)
    assert layer.shares.dtype == np.float32


def test_formula_worked_out_with_plain_loops_in_float64():
    """With C 3, B 2, T 4 and all eight tables random float64, the result and the shares match a loop-by-loop calculation within 1e-12, and the last row's shares differ."""
    rng = np.random.default_rng(5)
    layer = Attention(3, rng)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape))
    x = rng.standard_normal((2, 4, 3))

    result = layer.forward(x)

    B, T, C = 2, 4, 3
    expected_shares = np.zeros((B, T, T))
    expected_result = np.zeros((B, T, C))
    for b in range(B):
        q = [project(x[b, t], layer.query.weight, layer.query.bias) for t in range(T)]
        k = [project(x[b, s], layer.key.weight, layer.key.bias) for s in range(T)]
        v = [project(x[b, s], layer.value.weight, layer.value.bias) for s in range(T)]
        for t in range(T):
            exps = []
            for s in range(t + 1):
                dot = 0.0
                for i in range(C):
                    dot += q[t][i] * k[s][i]
                exps.append(math.exp(dot / math.sqrt(C)))
            total = sum(exps)
            mixed = [0.0] * C
            for s in range(t + 1):
                share = exps[s] / total
                expected_shares[b, t, s] = share
                for j in range(C):
                    mixed[j] += share * v[s][j]
            expected_result[b, t] = project(mixed, layer.out.weight, layer.out.bias)

    np.testing.assert_allclose(result, expected_result, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(layer.shares, expected_shares, rtol=1e-12, atol=1e-12)
    for b in range(B):
        assert np.ptp(expected_shares[b, 3]) > 0.05


def test_shares_are_between_0_and_1_add_to_1_and_are_exactly_zero_ahead():
    """Every share is from 0 to 1, each row of the (2, 5, 5) shares adds up to 1, and every share above the diagonal is exactly 0."""
    layer = Attention(D, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    w = layer.shares
    assert np.all((w >= 0) & (w <= 1))
    np.testing.assert_allclose(w.sum(axis=-1), 1, rtol=1e-5, atol=1e-6)
    ahead = np.triu(np.ones((5, 5), dtype=bool), k=1)
    assert np.all(w[:, ahead] == 0)


def test_first_token_looks_only_at_itself():
    """Row 0 of each text's shares is 1 then four zeros, and result[b, 0] is v[b, 0] @ out.weight + out.bias within 1e-6."""
    layer = Attention(D, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x)
    row = np.array([1, 0, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(layer.shares[:, 0], np.broadcast_to(row, (2, 5)))
    v0 = x[:, 0] @ layer.value.weight + layer.value.bias
    expected = v0 @ layer.out.weight + layer.out.bias
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-5, atol=1e-6)


def test_a_later_token_changes_nothing_before_it():
    """Changing the vector at position t leaves every result before t and every share row before t exactly the same."""
    layer = Attention(D, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    before = layer.forward(x).copy()
    before_w = layer.shares.copy()
    for t in range(5):
        x2 = x.copy()
        x2[:, t] += 1.0
        after = layer.forward(x2)
        np.testing.assert_array_equal(after[:, :t], before[:, :t])
        np.testing.assert_array_equal(layer.shares[:, :t], before_w[:, :t])


def test_swapping_two_earlier_tokens_keeps_the_result_and_swaps_their_shares():
    """Swapping tokens 0 and 1 keeps the result at position 3 within rounding and swaps the shares of 0 and 1 in row 3."""
    layer = Attention(D, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x).copy()
    w = layer.shares.copy()
    assert not np.allclose(w[:, 3, 0], w[:, 3, 1])
    x2 = x.copy()
    x2[:, [0, 1]] = x[:, [1, 0]]
    result2 = layer.forward(x2)
    w2 = layer.shares
    np.testing.assert_allclose(result2[:, 3], result[:, 3], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 0], w[:, 3, 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 1], w[:, 3, 0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 2:4], w[:, 3, 2:4], rtol=1e-5, atol=1e-6)


def test_each_text_is_worked_on_alone():
    """Each text gives the same result and shares whether it is run alone or inside a batch of two, within 1e-5."""
    layer = Attention(D, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    both = layer.forward(x).copy()
    both_w = layer.shares.copy()
    for b in range(2):
        alone = layer.forward(x[b : b + 1])
        np.testing.assert_allclose(alone, both[b : b + 1], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(layer.shares, both_w[b : b + 1], rtol=1e-5, atol=1e-6)


def test_zero_query_table_gives_equal_shares_over_the_tokens_it_may_see():
    """With query.weight all zero, each share in row t over s up to t is 1 / (t + 1), within 1e-6."""
    layer = Attention(D, np.random.default_rng(0))
    layer.query.weight[...] = 0
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    for t in range(5):
        np.testing.assert_allclose(layer.shares[:, t, : t + 1], 1 / (t + 1), rtol=0, atol=1e-6)


def test_any_length_works_and_lengths_can_change_between_calls():
    """One layer takes texts of 1, 7 and 3 tokens in turn; each gives a (2, T, 64) result and (2, T, T) shares with rows adding to 1, and one token gives shares of exactly 1."""
    layer = Attention(D, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for T in (1, 7, 3):
        x = rng.standard_normal((2, T, D), dtype=np.float32)
        result = layer.forward(x)
        assert result.shape == (2, T, D)
        assert layer.shares.shape == (2, T, T)
        np.testing.assert_allclose(layer.shares.sum(axis=-1), 1, rtol=1e-5, atol=1e-6)
        if T == 1:
            np.testing.assert_array_equal(layer.shares, np.ones((2, 1, 1), dtype=np.float32))


def test_float64_tables_and_input_give_float64_results():
    """With all eight tables and x in float64, the result and the shares are float64."""
    layer = Attention(D, np.random.default_rng(0))
    for obj, name in layer.parameters():
        setattr(obj, name, getattr(obj, name).astype(np.float64))
    x = np.random.default_rng(1).standard_normal((2, 5, D))
    result = layer.forward(x)
    assert result.dtype == np.float64
    assert layer.shares.dtype == np.float64


def test_forward_changes_neither_x_nor_the_tables():
    """After forward, x and all eight tables hold exactly the numbers they held before."""
    layer = Attention(D, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    x_before = x.copy()
    tables_before = [getattr(obj, name).copy() for obj, name in layer.parameters()]
    layer.forward(x)
    np.testing.assert_array_equal(x, x_before)
    for (obj, name), before in zip(layer.parameters(), tables_before):
        np.testing.assert_array_equal(getattr(obj, name), before)


def test_parameters_are_the_eight_tables_in_order():
    """parameters() gives eight (layer, name) pairs: query, key, value, out, each weight then bias, as the very same objects."""
    layer = Attention(D, np.random.default_rng(0))
    params = layer.parameters()
    expected = [
        (layer.query, "weight"),
        (layer.query, "bias"),
        (layer.key, "weight"),
        (layer.key, "bias"),
        (layer.value, "weight"),
        (layer.value, "bias"),
        (layer.out, "weight"),
        (layer.out, "bias"),
    ]
    assert len(params) == 8
    for (obj, name), (want_obj, want_name) in zip(params, expected):
        assert obj is want_obj
        assert name == want_name
