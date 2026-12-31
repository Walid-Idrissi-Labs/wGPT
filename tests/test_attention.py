"""Tests for attention: its four tables and starting numbers, the shares it takes, the causal mask, the result, and the dtypes."""

import math

import numpy as np
import pytest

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
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    for part in (layer.query, layer.key, layer.value, layer.out):
        assert isinstance(part, Linear)
        want = Linear(D, D, rng)
        np.testing.assert_array_equal(part.weight, want.weight)
        np.testing.assert_array_equal(part.bias, want.bias)


def test_starting_shapes_dtypes_zero_biases_and_count():
    """Each of the four layers has a (64, 64) float32 weight and a (64,) float32 zero bias, 16,640 numbers in all."""
    layer = Attention(D, 1, np.random.default_rng(0))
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
    """For a (2, 5, 64) float32 input, the result is (2, 5, 64) float32 and the shares are (2, 1, 5, 5) float32."""
    layer = Attention(D, 1, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x)
    assert result.shape == (2, 5, D)
    assert result.dtype == np.float32
    assert layer.shares.shape == (2, 1, 5, 5)
    assert layer.shares.dtype == np.float32


def test_formula_worked_out_with_plain_loops_in_float64():
    """With C 3, B 2, T 4 and all eight tables random float64, the result and the shares match a loop-by-loop calculation within 1e-12, and the last row's shares differ."""
    rng = np.random.default_rng(5)
    layer = Attention(3, 1, rng)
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
    np.testing.assert_allclose(layer.shares[:, 0], expected_shares, rtol=1e-12, atol=1e-12)
    for b in range(B):
        assert np.ptp(expected_shares[b, 3]) > 0.05


def test_shares_are_between_0_and_1_add_to_1_and_are_exactly_zero_ahead():
    """Every share is from 0 to 1, each row of the (2, 5, 5) shares adds up to 1, and every share above the diagonal is exactly 0."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    w = layer.shares[:, 0]
    assert np.all((w >= 0) & (w <= 1))
    np.testing.assert_allclose(w.sum(axis=-1), 1, rtol=1e-5, atol=1e-6)
    ahead = np.triu(np.ones((5, 5), dtype=bool), k=1)
    assert np.all(w[:, ahead] == 0)


def test_first_token_looks_only_at_itself():
    """Row 0 of each text's shares is 1 then four zeros, and result[b, 0] is v[b, 0] @ out.weight + out.bias within 1e-6."""
    layer = Attention(D, 1, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x)
    row = np.array([1, 0, 0, 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(layer.shares[:, 0, 0], np.broadcast_to(row, (2, 5)))
    v0 = x[:, 0] @ layer.value.weight + layer.value.bias
    expected = v0 @ layer.out.weight + layer.out.bias
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-5, atol=1e-6)


def test_a_later_token_changes_nothing_before_it():
    """Changing the vector at position t leaves every result before t and every share row before t exactly the same."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    before = layer.forward(x).copy()
    before_w = layer.shares.copy()
    for t in range(5):
        x2 = x.copy()
        x2[:, t] += 1.0
        after = layer.forward(x2)
        np.testing.assert_array_equal(after[:, :t], before[:, :t])
        np.testing.assert_array_equal(layer.shares[:, :, :t], before_w[:, :, :t])


def test_swapping_two_earlier_tokens_keeps_the_result_and_swaps_their_shares():
    """Swapping tokens 0 and 1 keeps the result at position 3 within rounding and swaps the shares of 0 and 1 in row 3."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    result = layer.forward(x).copy()
    w = layer.shares[:, 0].copy()
    assert not np.allclose(w[:, 3, 0], w[:, 3, 1])
    x2 = x.copy()
    x2[:, [0, 1]] = x[:, [1, 0]]
    result2 = layer.forward(x2)
    w2 = layer.shares[:, 0]
    np.testing.assert_allclose(result2[:, 3], result[:, 3], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 0], w[:, 3, 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 1], w[:, 3, 0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(w2[:, 3, 2:4], w[:, 3, 2:4], rtol=1e-5, atol=1e-6)


def test_each_text_is_worked_on_alone():
    """Each text gives the same result and shares whether it is run alone or inside a batch of two, within 1e-5."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    both = layer.forward(x).copy()
    both_w = layer.shares[:, 0].copy()
    for b in range(2):
        alone = layer.forward(x[b : b + 1])
        np.testing.assert_allclose(alone, both[b : b + 1], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(layer.shares[:, 0], both_w[b : b + 1], rtol=1e-5, atol=1e-6)


def test_zero_query_table_gives_equal_shares_over_the_tokens_it_may_see():
    """With query.weight all zero, each share in row t over s up to t is 1 / (t + 1), within 1e-6."""
    layer = Attention(D, 1, np.random.default_rng(0))
    layer.query.weight[...] = 0
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    for t in range(5):
        np.testing.assert_allclose(layer.shares[:, 0, t, : t + 1], 1 / (t + 1), rtol=0, atol=1e-6)


def test_any_length_works_and_lengths_can_change_between_calls():
    """One layer takes texts of 1, 7 and 3 tokens in turn; each gives a (2, T, 64) result and (2, 1, T, T) shares with rows adding to 1, and one token gives shares of exactly 1."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for T in (1, 7, 3):
        x = rng.standard_normal((2, T, D), dtype=np.float32)
        result = layer.forward(x)
        assert result.shape == (2, T, D)
        assert layer.shares.shape == (2, 1, T, T)
        np.testing.assert_allclose(layer.shares.sum(axis=-1), 1, rtol=1e-5, atol=1e-6)
        if T == 1:
            np.testing.assert_array_equal(layer.shares, np.ones((2, 1, 1, 1), dtype=np.float32))


def test_float64_tables_and_input_give_float64_results():
    """With all eight tables and x in float64, the result and the shares are float64."""
    layer = Attention(D, 1, np.random.default_rng(0))
    for obj, name in layer.parameters():
        setattr(obj, name, getattr(obj, name).astype(np.float64))
    x = np.random.default_rng(1).standard_normal((2, 5, D))
    result = layer.forward(x)
    assert result.dtype == np.float64
    assert layer.shares.dtype == np.float64


def test_forward_changes_neither_x_nor_the_tables():
    """After forward, x and all eight tables hold exactly the numbers they held before."""
    layer = Attention(D, 1, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    x_before = x.copy()
    tables_before = [getattr(obj, name).copy() for obj, name in layer.parameters()]
    layer.forward(x)
    np.testing.assert_array_equal(x, x_before)
    for (obj, name), before in zip(layer.parameters(), tables_before):
        np.testing.assert_array_equal(getattr(obj, name), before)


def test_parameters_are_the_eight_tables_in_order():
    """parameters() gives eight (layer, name) pairs: query, key, value, out, each weight then bias, as the very same objects."""
    layer = Attention(D, 1, np.random.default_rng(0))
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


def to_float64(layer):
    """Turn all eight tables of the layer into float64."""
    for obj, name in layer.parameters():
        setattr(obj, name, getattr(obj, name).astype(np.float64))


def kept_blame(layer):
    """The eight kept blames of the layer, in the same order as parameters()."""
    return [getattr(obj, name + "_grad") for obj, name in layer.parameters()]


def test_blame_on_x_and_on_all_eight_tables_matches_nudged_numbers():
    """With C 3, B 2, T 4 and all eight tables and x random float64, the blame on x (24 numbers) and on each table (48 numbers) matches nudging each number by 1e-6 up and down within 1e-7, and the last token's shares differ by more than 0.05 in both texts."""
    rng = np.random.default_rng(11)
    layer = Attention(3, 1, rng)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape))
    x = rng.standard_normal((2, 4, 3))
    R = rng.standard_normal((2, 4, 3))

    def loss():
        """The number L for the current tables and x."""
        return (layer.forward(x) * R).sum()

    layer.forward(x)
    dx = layer.backward(R).copy()
    kept = [g.copy() for g in kept_blame(layer)]
    for b in range(2):
        assert np.ptp(layer.shares[b, 0, 3]) > 0.05

    def nudged(arr):
        """The change in L per unit of each number of arr, found by nudging each number up and down by 1e-6."""
        grad = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + 1e-6
            up = loss()
            arr[idx] = old - 1e-6
            down = loss()
            arr[idx] = old
            grad[idx] = (up - down) / 2e-6
        return grad

    np.testing.assert_allclose(dx, nudged(x), rtol=0, atol=1e-7)
    for (obj, name), g in zip(layer.parameters(), kept):
        np.testing.assert_allclose(g, nudged(getattr(obj, name)), rtol=0, atol=1e-7)


def test_blame_on_x_and_the_eight_kept_blames_have_their_shapes_and_float32_dtype():
    """With float32 tables, x and grad, the blame on x is (2, 5, 64) float32, and each kept blame is float32 with the shape of its table."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D), dtype=np.float32)
    grad = rng.standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    dx = layer.backward(grad)
    assert dx.shape == (2, 5, D)
    assert dx.dtype == np.float32
    for (obj, name), g in zip(layer.parameters(), kept_blame(layer)):
        assert g.shape == getattr(obj, name).shape
        assert g.dtype == np.float32


def test_all_float64_gives_float64_blame_on_x_and_on_the_tables():
    """With all eight tables, x and grad in float64, the blame on x and each of the eight kept blames are float64."""
    layer = Attention(D, 1, np.random.default_rng(0))
    to_float64(layer)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D))
    grad = rng.standard_normal((2, 5, D))
    layer.forward(x)
    dx = layer.backward(grad)
    assert dx.dtype == np.float64
    for g in kept_blame(layer):
        assert g.dtype == np.float64


def test_twice_the_blame_in_gives_twice_the_blame_out():
    """After one forward, backward of 2 times grad gives twice the blame on x and twice each kept blame, within 1e-6 relative."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D), dtype=np.float32)
    grad = rng.standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    dx1 = layer.backward(grad).copy()
    kept1 = [g.copy() for g in kept_blame(layer)]
    dx2 = layer.backward(2 * grad)
    np.testing.assert_allclose(dx2, 2 * dx1, rtol=1e-6, atol=1e-12)
    for g2, g1 in zip(kept_blame(layer), kept1):
        np.testing.assert_allclose(g2, 2 * g1, rtol=1e-6, atol=1e-12)


def test_zero_grad_gives_zero_blame_everywhere():
    """A grad of all zeros gives a blame on x and on each of the eight tables that is 0 at every number."""
    layer = Attention(D, 1, np.random.default_rng(0))
    x = np.random.default_rng(1).standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    dx = layer.backward(np.zeros((2, 5, D), dtype=np.float32))
    assert np.all(dx == 0)
    for g in kept_blame(layer):
        assert np.all(g == 0)


def test_blame_on_tokens_after_the_one_with_blame_is_exactly_zero():
    """If grad is zero except at position 2 of 5 tokens, the blame on x at positions 3 and 4 is exactly 0 in both texts, and the blame at position 2 is not."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D), dtype=np.float32)
    grad = np.zeros((2, 5, D), dtype=np.float32)
    grad[:, 2] = rng.standard_normal((2, D), dtype=np.float32)
    layer.forward(x)
    dx = layer.backward(grad)
    assert np.all(dx[:, 3:] == 0)
    assert np.any(dx[:, 2] != 0)


def test_each_text_gets_the_same_blame_alone_or_in_a_batch():
    """In float64, each text gets the same blame on x alone or in a batch of two, and the kept blames of the batch are the sums of the two texts run alone, within 1e-10 relative."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    to_float64(layer)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D))
    grad = rng.standard_normal((2, 5, D))
    layer.forward(x)
    dx_batch = layer.backward(grad).copy()
    kept_batch = [g.copy() for g in kept_blame(layer)]
    kept_sum = [np.zeros_like(g) for g in kept_batch]
    for b in range(2):
        layer.forward(x[b : b + 1])
        dx_alone = layer.backward(grad[b : b + 1])
        np.testing.assert_allclose(dx_alone, dx_batch[b : b + 1], rtol=1e-10, atol=1e-12)
        for total, g in zip(kept_sum, kept_blame(layer)):
            total += g
    for got, want in zip(kept_batch, kept_sum):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_backward_changes_neither_grad_nor_x_nor_the_tables_nor_the_shares():
    """After backward, grad, x, all eight tables and layer.shares hold exactly the numbers they held before."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5, D), dtype=np.float32)
    grad = rng.standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x)
    x_before, grad_before = x.copy(), grad.copy()
    shares_before = layer.shares.copy()
    tables_before = [getattr(obj, name).copy() for obj, name in layer.parameters()]
    layer.backward(grad)
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(grad, grad_before)
    np.testing.assert_array_equal(layer.shares, shares_before)
    for (obj, name), before in zip(layer.parameters(), tables_before):
        np.testing.assert_array_equal(getattr(obj, name), before)


def test_backward_follows_the_latest_forward():
    """After forward on a 3-token text and then a 5-token text, backward matches a fresh layer with the same tables that only ran the 5-token text, within 1e-6."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    rng = np.random.default_rng(1)
    x1 = rng.standard_normal((2, 3, D), dtype=np.float32)
    x2 = rng.standard_normal((2, 5, D), dtype=np.float32)
    grad = rng.standard_normal((2, 5, D), dtype=np.float32)
    layer.forward(x1)
    layer.forward(x2)
    dx = layer.backward(grad).copy()
    kept = [g.copy() for g in kept_blame(layer)]
    fresh = Attention(D, 1, np.random.default_rng(0))
    for (obj, name), (fresh_obj, fresh_name) in zip(layer.parameters(), fresh.parameters()):
        setattr(fresh_obj, fresh_name, getattr(obj, name).copy())
    fresh.forward(x2)
    np.testing.assert_allclose(dx, fresh.backward(grad), rtol=1e-6, atol=1e-7)
    for g, fresh_g in zip(kept, kept_blame(fresh)):
        np.testing.assert_allclose(g, fresh_g, rtol=1e-6, atol=1e-7)


def test_one_token_gives_no_blame_to_query_or_key():
    """With one token per text, the query and key weights and biases get blame exactly 0, while value.weight_grad and out.weight_grad are not all 0."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 1, D), dtype=np.float32)
    grad = rng.standard_normal((2, 1, D), dtype=np.float32)
    layer.forward(x)
    layer.backward(grad)
    assert np.all(layer.query.weight_grad == 0)
    assert np.all(layer.query.bias_grad == 0)
    assert np.all(layer.key.weight_grad == 0)
    assert np.all(layer.key.bias_grad == 0)
    assert not np.all(layer.value.weight_grad == 0)
    assert not np.all(layer.out.weight_grad == 0)


def test_key_bias_gets_no_blame_for_any_number_of_tokens():
    """In float64 with sharpened query and key tables, key.bias_grad is 0 within 1e-9 for texts of 1, 2, 4 and 7 tokens."""
    layer = Attention(D, 1, np.random.default_rng(0))
    sharpen(layer)
    to_float64(layer)
    rng = np.random.default_rng(1)
    for T in (1, 2, 4, 7):
        x = rng.standard_normal((2, T, D))
        grad = rng.standard_normal((2, T, D))
        layer.forward(x)
        layer.backward(grad)
        np.testing.assert_allclose(layer.key.bias_grad, 0, rtol=0, atol=1e-9)


def test_query_value_and_out_biases_get_blame_with_four_tokens():
    """With standard normal tables, x and grad of 2 texts of 4 tokens, query.bias_grad, value.bias_grad and out.bias_grad are not all 0."""
    layer = Attention(D, 1, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape))
    x = rng.standard_normal((2, 4, D))
    grad = rng.standard_normal((2, 4, D))
    layer.forward(x)
    layer.backward(grad)
    assert np.any(layer.query.bias_grad != 0)
    assert np.any(layer.value.bias_grad != 0)
    assert np.any(layer.out.bias_grad != 0)


def test_a_small_step_against_the_blame_lowers_the_loss():
    """With L equal to (forward(x) * R).sum() in float64, taking 1e-3 times the kept blame away from each of the eight tables makes L smaller."""
    rng = np.random.default_rng(12)
    layer = Attention(3, 1, rng)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape))
    x = rng.standard_normal((2, 4, 3))
    R = rng.standard_normal((2, 4, 3))
    layer.forward(x)
    layer.backward(R)
    kept = [g.copy() for g in kept_blame(layer)]
    before = (layer.forward(x) * R).sum()
    for (obj, name), g in zip(layer.parameters(), kept):
        setattr(obj, name, getattr(obj, name) - 1e-3 * g)
    after = (layer.forward(x) * R).sum()
    assert after < before


def test_heads_formula_worked_out_with_plain_loops_in_float64():
    """With d_model 8, 2 or 4 heads, 2 texts of 5 tokens and random float64 tables and x, the result and the shares match a loop-by-loop calculation within 1e-12."""
    for H in (2, 4):
        rng = np.random.default_rng(21)
        layer = Attention(8, H, rng)
        for obj, name in layer.parameters():
            setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
        x = rng.standard_normal((2, 5, 8)) * 0.5

        result = layer.forward(x)

        B, T, C = 2, 5, 8
        D = C // H
        expected_shares = np.zeros((B, H, T, T))
        expected_result = np.zeros((B, T, C))
        for b in range(B):
            q = [project(x[b, t], layer.query.weight, layer.query.bias) for t in range(T)]
            k = [project(x[b, s], layer.key.weight, layer.key.bias) for s in range(T)]
            v = [project(x[b, s], layer.value.weight, layer.value.bias) for s in range(T)]
            mixed = [[0.0] * C for _ in range(T)]
            for h in range(H):
                for t in range(T):
                    scores = []
                    for s in range(t + 1):
                        dot = 0.0
                        for i in range(D):
                            dot += q[t][h * D + i] * k[s][h * D + i]
                        scores.append(dot / math.sqrt(D))
                    top = max(scores)
                    exps = [math.exp(sc - top) for sc in scores]
                    total = sum(exps)
                    for s in range(t + 1):
                        share = exps[s] / total
                        expected_shares[b, h, t, s] = share
                        for j in range(D):
                            mixed[t][h * D + j] += share * v[s][h * D + j]
            for t in range(T):
                expected_result[b, t] = project(mixed[t], layer.out.weight, layer.out.bias)

        assert layer.shares.shape == (2, H, 5, 5)
        np.testing.assert_allclose(result, expected_result, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(layer.shares, expected_shares, rtol=1e-12, atol=1e-12)


def test_one_head_is_the_formula_over_all_the_numbers():
    """With one head, the result equals softmax(Q @ K.T / sqrt(8)) @ V and then out, worked out with numpy for each text, within 1e-12."""
    rng = np.random.default_rng(22)
    layer = Attention(8, 1, rng)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
    x = rng.standard_normal((2, 5, 8)) * 0.5

    result = layer.forward(x)

    ahead = np.triu(np.ones((5, 5), dtype=bool), k=1)
    for b in range(2):
        Q = x[b] @ layer.query.weight + layer.query.bias
        K = x[b] @ layer.key.weight + layer.key.bias
        V = x[b] @ layer.value.weight + layer.value.bias
        scores = Q @ K.T / np.sqrt(8)
        scores[ahead] = -np.inf
        exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
        shares = exps / exps.sum(axis=-1, keepdims=True)
        want = (shares @ V) @ layer.out.weight + layer.out.bias
        np.testing.assert_allclose(result[b], want, rtol=1e-12, atol=1e-12)


def test_shares_of_every_head_add_to_1_and_are_exactly_zero_ahead():
    """With 4 heads of d_model 8, the shares are (2, 4, 5, 5), every row of every head adds up to 1, every share above the diagonal is exactly 0, and all shares are from 0 to 1."""
    rng = np.random.default_rng(23)
    layer = Attention(8, 4, rng)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
    x = rng.standard_normal((2, 5, 8)) * 0.5
    layer.forward(x)
    w = layer.shares
    assert w.shape == (2, 4, 5, 5)
    assert np.all((w >= 0) & (w <= 1))
    np.testing.assert_allclose(w.sum(axis=-1), 1, rtol=1e-12, atol=1e-12)
    ahead = np.triu(np.ones((5, 5), dtype=bool), k=1)
    assert np.all(w[:, :, ahead] == 0)


def test_heads_look_differently():
    """With random float64 tables, sharpened, the shares of head 0 and head 1 differ by more than 0.01 somewhere."""
    layer = Attention(8, 2, np.random.default_rng(0))
    rng = np.random.default_rng(24)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
    sharpen(layer)
    x = rng.standard_normal((2, 5, 8)) * 0.5
    layer.forward(x)
    assert np.max(np.abs(layer.shares[:, 0] - layer.shares[:, 1])) > 0.01


def test_a_head_reads_only_its_own_numbers():
    """With 2 heads, adding 1.0 to the columns of key.weight that belong to head 1 leaves the shares of head 0 exactly the same and changes those of head 1 by more than 0.001 somewhere."""
    layer = Attention(8, 2, np.random.default_rng(0))
    rng = np.random.default_rng(25)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
    x = rng.standard_normal((2, 5, 8)) * 0.5
    layer.forward(x)
    before = layer.shares.copy()
    layer.key.weight[:, 4:8] += 1.0
    layer.forward(x)
    assert np.array_equal(layer.shares[:, 0], before[:, 0])
    assert np.max(np.abs(layer.shares[:, 1] - before[:, 1])) > 0.001


def test_number_of_heads_must_divide_d_model():
    """Attention(8, 3, rng) raises AssertionError, while 1, 2, 4 and 8 heads for d_model 8 are accepted."""
    with pytest.raises(AssertionError):
        Attention(8, 3, np.random.default_rng(0))
    for H in (1, 2, 4, 8):
        Attention(8, H, np.random.default_rng(0))


def test_starting_tables_do_not_depend_on_the_number_of_heads():
    """Attention(8, n, default_rng(5)) with 1, 2 and 4 heads has equal starting tables, and n_head is kept as given."""
    layers = {H: Attention(8, H, np.random.default_rng(5)) for H in (1, 2, 4)}
    for H, layer in layers.items():
        assert layer.n_head == H
    first = layers[1]
    for H in (2, 4):
        for (obj, name), (want_obj, want_name) in zip(layers[H].parameters(), first.parameters()):
            assert np.array_equal(getattr(obj, name), getattr(want_obj, want_name))


def test_blame_with_several_heads_matches_nudged_numbers():
    """With 2 and with 4 heads, d_model 8, 2 texts of 4 tokens and random float64 tables, x and grad, the blame on x and on each of the eight tables matches nudging each number by 1e-6 up and down within 1e-6."""
    for H in (2, 4):
        rng = np.random.default_rng(26)
        layer = Attention(8, H, rng)
        for obj, name in layer.parameters():
            setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
        x = rng.standard_normal((2, 4, 8)) * 0.5
        R = rng.standard_normal((2, 4, 8))

        def loss():
            """The number L for the current tables and x."""
            return (layer.forward(x) * R).sum()

        def nudged(arr):
            """The change in L per unit of each number of arr, found by nudging each number up and down by 1e-6."""
            grad = np.zeros_like(arr)
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + 1e-6
                up = loss()
                arr[idx] = old - 1e-6
                down = loss()
                arr[idx] = old
                grad[idx] = (up - down) / 2e-6
            return grad

        layer.forward(x)
        dx = layer.backward(R).copy()
        kept = [g.copy() for g in kept_blame(layer)]

        np.testing.assert_allclose(dx, nudged(x), rtol=0, atol=1e-6)
        for (obj, name), g in zip(layer.parameters(), kept):
            np.testing.assert_allclose(g, nudged(getattr(obj, name)), rtol=0, atol=1e-6)


def test_blame_with_several_heads_reaches_no_later_token():
    """With 2 heads, a grad that is zero except at token 1 of each text gives a blame on x that is exactly 0 at tokens 2 and later."""
    layer = Attention(8, 2, np.random.default_rng(0))
    to_float64(layer)
    rng = np.random.default_rng(27)
    x = rng.standard_normal((2, 5, 8)) * 0.5
    grad = np.zeros((2, 5, 8))
    grad[:, 1] = rng.standard_normal((2, 8))
    layer.forward(x)
    dx = layer.backward(grad)
    assert np.all(dx[:, 2:] == 0)


def test_key_bias_gets_no_blame_with_several_heads():
    """With 4 heads, d_model 8, 5 tokens and random float64 tables and grad, key.bias_grad is 0 within 1e-12 and query.bias_grad is not all 0."""
    layer = Attention(8, 4, np.random.default_rng(0))
    rng = np.random.default_rng(28)
    for obj, name in layer.parameters():
        setattr(obj, name, rng.standard_normal(getattr(obj, name).shape) * 0.5)
    x = rng.standard_normal((2, 5, 8)) * 0.5
    grad = rng.standard_normal((2, 5, 8))
    layer.forward(x)
    layer.backward(grad)
    np.testing.assert_allclose(layer.key.bias_grad, 0, rtol=0, atol=1e-12)
    assert np.any(layer.query.bias_grad != 0)


def test_float32_stays_float32_with_several_heads():
    """A fresh Attention(8, 2, rng) with float32 x gives a float32 result and float32 shares of shape (2, 2, 5, 5), and with a float32 grad the blame on x and the blames on the four layers are float32."""
    layer = Attention(8, 2, np.random.default_rng(0))
    rng = np.random.default_rng(29)
    x = rng.standard_normal((2, 5, 8), dtype=np.float32)
    grad = rng.standard_normal((2, 5, 8), dtype=np.float32)
    result = layer.forward(x)
    assert result.dtype == np.float32
    assert layer.shares.shape == (2, 2, 5, 5)
    assert layer.shares.dtype == np.float32
    dx = layer.backward(grad)
    assert dx.dtype == np.float32
    for part in (layer.query, layer.key, layer.value, layer.out):
        assert part.weight_grad.dtype == np.float32
        assert part.bias_grad.dtype == np.float32
