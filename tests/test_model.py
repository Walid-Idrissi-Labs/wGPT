"""Tests for the GPT model: config defaults, table shapes, the embedding start, the position table, forward through the embedding and positions, attention, MLP and unembedding, position rules, and generate."""

import math

import numpy as np
import pytest

from wgpt.attention import Attention
from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.mlp import MLP
from wgpt.model import GPT, Config

VOCAB, D = 87, 64


def project(vec, table, bias):
    """One vector times a table plus the bias, summed one product at a time in plain loops."""
    result = []
    for j in range(table.shape[1]):
        total = bias[j]
        for i in range(len(vec)):
            total += vec[i] * table[i, j]
        result.append(total)
    return result


def numpy_logits(model, ids, use_attention=True, use_positions=True):
    """Logits worked out in numpy: embedding plus position rows if asked, attention text by text and head by head if asked, the MLP, then unembedding."""
    x = model.embedding.weight[ids]
    if use_positions:
        x = x + model.position.weight[:ids.shape[1]]
    if use_attention:
        att = model.attention
        H = att.n_head
        D = x.shape[2] // H
        mask = np.tri(ids.shape[1], dtype=bool)
        added = []
        for xb in x:
            Q = xb @ att.query.weight + att.query.bias
            K = xb @ att.key.weight + att.key.bias
            V = xb @ att.value.weight + att.value.bias
            heads = []
            for h in range(H):
                cols = slice(h * D, (h + 1) * D)
                scores = np.where(mask, Q[:, cols] @ K[:, cols].T / math.sqrt(D), -np.inf)
                e = np.exp(scores - scores.max(axis=1, keepdims=True))
                shares = e / e.sum(axis=1, keepdims=True)
                heads.append(shares @ V[:, cols])
            added.append(np.concatenate(heads, axis=1) @ att.out.weight + att.out.bias)
        x = x + np.stack(added)
    fired = np.maximum(x @ model.mlp.hidden.weight + model.mlp.hidden.bias, 0)
    x = x + (fired @ model.mlp.out.weight + model.mlp.out.bias)
    return x @ model.unembedding.weight + model.unembedding.bias


def small_model():
    """A float64 model with vocab 9, d_model 8 and 2 heads whose every table is random, so attention clearly matters."""
    rng = np.random.default_rng(21)
    model = GPT(Config(vocab_size=9, d_model=8, n_head=2), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
    return model


def small_generate_model():
    """A float64 model with vocab 8, d_model 4, 2 heads and context 5, every table random, and END (id 0) almost never drawn."""
    rng = np.random.default_rng(31)
    model = GPT(Config(vocab_size=8, d_model=4, context=5, n_head=2), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
    model.unembedding.bias[0] = -100
    return model


def test_config_defaults_and_override():
    """d_model defaults to 64, context to 128 and n_head to 4; explicit values are kept and set the table sizes, the position table, the MLP and attention included."""
    assert Config(vocab_size=VOCAB).d_model == 64
    assert Config(vocab_size=VOCAB).context == 128
    assert Config(vocab_size=VOCAB).n_head == 4
    assert Config(vocab_size=VOCAB, n_head=2).n_head == 2
    small = Config(vocab_size=VOCAB, d_model=16, context=32)
    assert small.d_model == 16
    assert small.context == 32
    model = GPT(small, np.random.default_rng(0))
    assert model.context == 32
    assert model.embedding.weight.shape == (VOCAB, 16)
    assert model.position.weight.shape == (32, 16)
    assert model.unembedding.weight.shape == (16, VOCAB)
    assert model.mlp.hidden.weight.shape == (16, 64)
    assert model.mlp.out.weight.shape == (64, 16)
    for part in (model.attention.query, model.attention.key, model.attention.value, model.attention.out):
        assert part.weight.shape == (16, 16)


def test_table_shapes_for_default_config():
    """embedding.weight is (87, 64); position.weight is (128, 64) float32; unembedding is (64, 87) and (87,); the MLP hidden layer is (64, 256) and (256,), its out layer (256, 64) and (64,); the eight attention tables are (64, 64) and (64,), and all tables hold 69,143 numbers."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    assert model.embedding.weight.shape == (VOCAB, D)
    assert model.position.weight.shape == (128, D)
    assert model.position.weight.dtype == np.float32
    assert model.unembedding.weight.shape == (D, VOCAB)
    assert model.unembedding.bias.shape == (VOCAB,)
    assert model.mlp.hidden.weight.shape == (64, 256)
    assert model.mlp.hidden.bias.shape == (256,)
    assert model.mlp.out.weight.shape == (256, 64)
    assert model.mlp.out.bias.shape == (64,)
    for part in (model.attention.query, model.attention.key, model.attention.value, model.attention.out):
        assert part.weight.shape == (64, 64)
        assert part.bias.shape == (64,)
    assert sum(getattr(layer, name).size for layer, name in model.parameters()) == 69143


def test_embedding_table_matches_a_plain_embedding():
    """The first thing built from the rng is the embedding table, equal to Embedding(87, 64, default_rng(0))."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    alone = Embedding(VOCAB, D, np.random.default_rng(0))
    np.testing.assert_array_equal(model.embedding.weight, alone.weight)


def test_forward_shape_and_formula():
    """Logits for (2, 5) ids are (2, 5, 87) float32 and equal the embedding plus position rows, then attention, then the MLP, then unembedding, all worked out in numpy."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    logits = model.forward(ids)
    assert logits.shape == (2, 5, VOCAB)
    assert logits.dtype == np.float32
    np.testing.assert_allclose(logits, numpy_logits(model, ids), rtol=1e-5, atol=1e-7)


def test_forward_matches_a_plain_loop_on_a_tiny_float64_model():
    """On a float64 model with vocab 7, d_model 3 and context 5 (12 neurons), forward equals a plain loop that adds position rows, then runs attention and the MLP; some neurons fire while others stay silent, and attention does not just share evenly."""
    rng = np.random.default_rng(11)
    model = GPT(Config(vocab_size=7, d_model=3, context=5, n_head=1), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
    ids = np.array([[1, 4, 1, 6, 0], [2, 2, 5, 3, 4]])
    table = model.embedding.weight
    position = model.position.weight
    att = model.attention
    w1, b1 = model.mlp.hidden.weight, model.mlp.hidden.bias
    w2, b2 = model.mlp.out.weight, model.mlp.out.bias
    u, c = model.unembedding.weight, model.unembedding.bias
    expected = np.zeros((2, 5, 7))
    fired, silent, uneven = 0, 0, False
    for b in range(2):
        xs = [[table[ids[b, t]][i] + position[t][i] for i in range(3)] for t in range(5)]
        qs = [project(x, att.query.weight, att.query.bias) for x in xs]
        ks = [project(x, att.key.weight, att.key.bias) for x in xs]
        vs = [project(x, att.value.weight, att.value.bias) for x in xs]
        for t in range(5):
            exps = [math.exp(sum(qs[t][i] * ks[s][i] for i in range(3)) / math.sqrt(3)) for s in range(t + 1)]
            total = sum(exps)
            shares = [e / total for e in exps]
            uneven = uneven or any(abs(sh - 1 / (t + 1)) > 0.01 for sh in shares)
            mix = [sum(shares[s] * vs[s][j] for s in range(t + 1)) for j in range(3)]
            added = project(mix, att.out.weight, att.out.bias)
            x = [xs[t][i] + added[i] for i in range(3)]
            fired_values = np.zeros(12)
            for j in range(12):
                pre = sum(x[i] * w1[i, j] for i in range(3)) + b1[j]
                if pre > 0:
                    fired += 1
                    fired_values[j] = pre
                else:
                    silent += 1
            y = [x[i] + sum(fired_values[j] * w2[j, i] for j in range(12)) + b2[i] for i in range(3)]
            for k in range(7):
                expected[b, t, k] = sum(y[i] * u[i, k] for i in range(3)) + c[k]
    assert fired > 0 and silent > 0 and uneven
    np.testing.assert_allclose(model.forward(ids), expected, rtol=1e-10, atol=1e-10)


def test_attention_adds_to_the_vector_and_does_not_replace_it():
    """With attention on, the logits differ from the formula without it (position rows in both); with attention.out set to 0 they equal that formula."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    without = numpy_logits(model, ids, use_attention=False)
    assert not np.allclose(model.forward(ids), without, rtol=1e-5, atol=1e-7)
    model.attention.out.weight[...] = 0
    model.attention.out.bias[...] = 0
    np.testing.assert_allclose(model.forward(ids), without, rtol=1e-5, atol=1e-7)


def test_with_attention_and_mlp_switched_off_the_logits_are_plain():
    """With attention.out and mlp.out (weight and bias) all set to 0, the logits equal the plain embedding plus position rows, then unembedding formula."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    plain = (model.embedding.weight[ids] + model.position.weight[:5]) @ model.unembedding.weight + model.unembedding.bias
    for layer in (model.attention.out, model.mlp.out):
        layer.weight[...] = 0
        layer.bias[...] = 0
    np.testing.assert_allclose(model.forward(ids), plain, rtol=1e-5, atol=1e-7)


def test_model_tables_are_made_in_order_embedding_unembedding_mlp_then_attention_then_position():
    """GPT(Config(vocab_size=87)) from default_rng(0) has the same tables as Embedding, Linear, MLP, Attention and a 128-row position Embedding made in that order from one default_rng(0)."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    rng = np.random.default_rng(0)
    embedding = Embedding(VOCAB, D, rng)
    unembedding = Linear(D, VOCAB, rng)
    mlp = MLP(D, rng)
    attention = Attention(D, 4, rng)
    position = Embedding(128, D, rng)
    np.testing.assert_array_equal(model.embedding.weight, embedding.weight)
    np.testing.assert_array_equal(model.position.weight, position.weight)
    np.testing.assert_array_equal(model.unembedding.weight, unembedding.weight)
    np.testing.assert_array_equal(model.unembedding.bias, unembedding.bias)
    np.testing.assert_array_equal(model.mlp.hidden.weight, mlp.hidden.weight)
    np.testing.assert_array_equal(model.mlp.hidden.bias, mlp.hidden.bias)
    np.testing.assert_array_equal(model.mlp.out.weight, mlp.out.weight)
    np.testing.assert_array_equal(model.mlp.out.bias, mlp.out.bias)
    for part, want in (
        (model.attention.query, attention.query),
        (model.attention.key, attention.key),
        (model.attention.value, attention.value),
        (model.attention.out, attention.out),
    ):
        np.testing.assert_array_equal(part.weight, want.weight)
        np.testing.assert_array_equal(part.bias, want.bias)


def test_positions_are_added_and_do_not_replace_the_embedding():
    """With the position rows in, the logits differ from the formula without them; with the position table set to 0 they equal it."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    without = numpy_logits(model, ids, use_positions=False)
    assert not np.allclose(model.forward(ids), without, rtol=1e-5, atol=1e-7)
    model.position.weight[...] = 0
    np.testing.assert_allclose(model.forward(ids), without, rtol=1e-5, atol=1e-7)


def test_the_same_token_at_two_places_gives_different_logits():
    """With attention and the MLP switched off, the token 5 at places 0 and 2 gives logits that differ by the position rows through the unembedding."""
    model = small_model()
    for layer in (model.attention.out, model.mlp.out):
        layer.weight[...] = 0
        layer.bias[...] = 0
    logits = model.forward(np.array([[5, 5, 5, 5]]))
    gap = logits[0, 0] - logits[0, 2]
    assert np.abs(gap).max() > 1e-3
    expected = (model.position.weight[0] - model.position.weight[2]) @ model.unembedding.weight
    np.testing.assert_allclose(gap, expected, rtol=0, atol=1e-12)


def test_position_rows_beyond_the_text_are_not_used():
    """With a text of 6 tokens, adding 1 to position rows 6 and later changes no logit; adding 1 to row 3 leaves places 0 to 2 the same and changes place 3."""
    model = small_model()
    ids = np.array([[5, 2, 5, 7, 1, 5]])
    base = model.forward(ids)
    model.position.weight[6:] += 1
    np.testing.assert_allclose(model.forward(ids), base, rtol=0, atol=1e-12)
    base = model.forward(ids)
    model.position.weight[3] += 1
    out = model.forward(ids)
    np.testing.assert_allclose(out[:, :3], base[:, :3], rtol=0, atol=1e-12)
    assert np.abs(out[0, 3] - base[0, 3]).max() > 1e-3


def test_a_later_token_changes_nothing_before_it():
    """Changing the token at place 3 leaves the logits at places 0, 1 and 2 the same, and changes the logits at places 3, 4 and 5."""
    model = small_model()
    ids = np.array([[5, 2, 5, 7, 1, 5]])
    base = model.forward(ids)
    changed = ids.copy()
    changed[0, 3] = 8
    out = model.forward(changed)
    np.testing.assert_allclose(out[:, :3], base[:, :3], rtol=0, atol=1e-12)
    for t in (3, 4, 5):
        assert np.abs(out[0, t] - base[0, t]).max() > 1e-3


def test_the_start_of_a_text_does_not_depend_on_what_follows():
    """forward on the first 3 tokens gives the same logits as the first 3 places of forward on all 6."""
    model = small_model()
    ids = np.array([[5, 2, 5, 7, 1, 5]])
    np.testing.assert_allclose(model.forward(ids[:, :3]), model.forward(ids)[:, :3], rtol=0, atol=1e-12)


def test_an_earlier_token_changes_later_places_and_the_same_token_can_differ():
    """Changing the token at place 0 changes the logits at place 2, and the same token 5 at places 0, 2 and 5 gives different logits."""
    model = small_model()
    ids = np.array([[5, 2, 5, 7, 1, 5]])
    base = model.forward(ids)[0]
    changed = ids.copy()
    changed[0, 0] = 8
    assert np.abs(model.forward(changed)[0, 2] - base[2]).max() > 1e-3
    for a, b in ((0, 2), (0, 5), (2, 5)):
        assert np.abs(base[a] - base[b]).max() > 1e-3


def test_place_zero_sees_only_its_own_token():
    """Two texts that start with the same token and go on differently have the same logits at place 0."""
    model = small_model()
    ids = np.array([[5, 2, 5, 7, 1, 5], [5, 8, 0, 3, 3, 1]])
    out = model.forward(ids)
    np.testing.assert_allclose(out[0, 0], out[1, 0], rtol=0, atol=1e-12)


def test_forward_refuses_a_text_longer_than_the_context():
    """With context 6, texts of 6 tokens work for one or three texts, and a text of 7 tokens raises AssertionError."""
    model = GPT(Config(vocab_size=8, d_model=4, context=6, n_head=2), np.random.default_rng(0))
    assert model.forward(np.zeros((1, 6), dtype=np.uint16)).shape == (1, 6, 8)
    assert model.forward(np.zeros((3, 6), dtype=np.uint16)).shape == (3, 6, 8)
    with pytest.raises(AssertionError):
        model.forward(np.zeros((1, 7), dtype=np.uint16))


def test_untrained_logits_are_tiny():
    """Before training, every logit has absolute value below 0.05 with the default sizes."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.arange(VOCAB, dtype=np.uint16).reshape(1, VOCAB)
    assert np.abs(model.forward(ids)).max() < 0.05


def without_end():
    """A model that never draws END (id 0), so that only count decides how much it writes."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    model.unembedding.bias[0] = -100
    return model


def test_generate_keeps_prompt_and_adds_count_ids():
    """generate returns the prompt first, then count new ids in range; the prompt is not changed and count 0 gives it back."""
    model = without_end()
    prompt = np.arange(9, dtype=np.uint16)
    before = prompt.copy()
    out = model.generate(prompt, 20, np.random.default_rng(1))
    assert out.shape == (29,)
    np.testing.assert_array_equal(out[:9], prompt)
    assert out.min() >= 0 and out.max() < VOCAB
    np.testing.assert_array_equal(prompt, before)
    np.testing.assert_array_equal(model.generate(prompt, 0, np.random.default_rng(1)), prompt)


def test_generate_same_seed_same_tokens():
    """The same seed gives the same 40 new tokens; another seed gives different ones."""
    model = without_end()
    prompt = np.arange(9, dtype=np.uint16)
    first = model.generate(prompt, 40, np.random.default_rng(1))
    again = model.generate(prompt, 40, np.random.default_rng(1))
    other = model.generate(prompt, 40, np.random.default_rng(2))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_generate_tiny_temperature_takes_the_top_score():
    """At temperature 1e-7 each new token is the argmax of the scores, the same as a plain greedy loop."""
    model = without_end()
    prompt = np.arange(9, dtype=np.uint16)
    text = list(prompt)
    for _ in range(30):
        scores = model.forward(np.array(text, dtype=np.uint16)[None])[0, -1]
        text.append(int(np.argmax(scores)))
    out = model.generate(prompt, 30, np.random.default_rng(3), temperature=1e-7)
    np.testing.assert_array_equal(out, text)


def test_generate_tiny_temperature_takes_the_top_score_in_the_last_window():
    """At temperature 1e-7 each new token is the argmax of the scores on the last 5 tokens, in a greedy loop that goes past the context."""
    model = small_generate_model()
    prompt = np.array([2, 7, 4], dtype=np.uint16)
    text = list(prompt)
    for _ in range(12):
        scores = model.forward(np.array(text[-5:], dtype=np.uint16)[None])[0, -1]
        text.append(int(np.argmax(scores)))
    out = model.generate(prompt, 12, np.random.default_rng(3), temperature=1e-7)
    np.testing.assert_array_equal(out, text)


def test_a_prompt_longer_than_the_context_is_fine_and_only_its_last_tokens_count():
    """A 12-token prompt works, and for several seeds its new tokens equal those from its last 5 tokens alone and do not change when the first 7 tokens change."""
    model = small_generate_model()
    prompt = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 0], dtype=np.uint16)
    other = prompt.copy()
    other[:7] = 0
    for seed in range(5):
        full = model.generate(prompt, 10, np.random.default_rng(seed))
        short = model.generate(prompt[-5:], 10, np.random.default_rng(seed))
        np.testing.assert_array_equal(full[12:], short[5:])
        changed = model.generate(other, 10, np.random.default_rng(seed))
        np.testing.assert_array_equal(changed[12:], full[12:])


def test_generate_draws_follow_the_probabilities():
    """With scores fixed to log(0.7, 0.2, 0.1), each token's share of 3000 new ones is within 0.03 of its probability."""
    model = GPT(Config(vocab_size=4, d_model=4, n_head=2), np.random.default_rng(0))
    model.unembedding.weight[:] = 0
    model.unembedding.bias[:] = [-100, *np.log([0.7, 0.2, 0.1])]        # END practically never comes, or it would stop the draws
    out = model.generate(np.array([1]), 3000, np.random.default_rng(4))
    shares = np.bincount(out[1:], minlength=4)[1:] / 3000
    assert np.all(np.abs(shares - [0.7, 0.2, 0.1]) < 0.03)


def test_generate_stops_at_end():
    """Drawing END (id 0) stops the writing and END is kept. count is the limit, and an END already in the prompt stops nothing."""
    model = GPT(Config(vocab_size=4, d_model=4, n_head=2), np.random.default_rng(0))
    model.embedding.weight[:] = 100 * np.eye(4)
    model.unembedding.weight[:] = np.roll(np.eye(4), 1, axis=1)         # after 1 always comes 2, after 2 comes 3, after 3 END, after END 1
    write = lambda prompt, count: model.generate(np.array(prompt), count, np.random.default_rng(0)).tolist()
    assert write([1], 20) == [1, 2, 3, 0]
    assert write([1], 2) == [1, 2, 3]
    assert write([3, 0], 20) == [3, 0, 1, 2, 3, 0]


def test_forward_with_two_and_four_heads_matches_the_formula():
    """With 2 and with 4 heads, on a float64 model with random tables, forward equals the per-head formula worked out in numpy within 1e-10."""
    for n_head in (2, 4):
        rng = np.random.default_rng(22)
        model = GPT(Config(vocab_size=9, d_model=8, context=6, n_head=n_head), rng)
        for layer, name in model.parameters():
            setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
        ids = rng.integers(0, 9, size=(2, 5))
        np.testing.assert_allclose(model.forward(ids), numpy_logits(model, ids), rtol=0, atol=1e-10)


def test_the_number_of_heads_changes_the_scores():
    """With the same ids and the same random tables, a model with 1 head and one with 2 heads give scores that differ by more than 1e-3 somewhere."""
    ids = np.array([[5, 2, 5, 7, 1, 5]])
    outs = []
    for n_head in (1, 2):
        model = GPT(Config(vocab_size=9, d_model=8, context=6, n_head=n_head), np.random.default_rng(23))
        table_rng = np.random.default_rng(24)
        for layer, name in model.parameters():
            setattr(layer, name, table_rng.standard_normal(getattr(layer, name).shape))
        outs.append(model.forward(ids))
    assert np.abs(outs[0] - outs[1]).max() > 1e-3


def test_starting_tables_do_not_depend_on_the_number_of_heads():
    """Models with 1, 2, 4 and 8 heads from the same seed start with equal tables, and the 16 tables hold 69,143 numbers in all."""
    models = [GPT(Config(vocab_size=87, n_head=h), np.random.default_rng(0)) for h in (1, 2, 4, 8)]
    first = models[0].parameters()
    assert len(first) == 16
    for model in models[1:]:
        for (layer_a, name), (layer_b, _) in zip(first, model.parameters()):
            np.testing.assert_array_equal(getattr(layer_a, name), getattr(layer_b, name))
    assert sum(getattr(layer, name).size for layer, name in first) == 69143


def test_shares_have_one_table_per_head():
    """After forward on 3 texts of 7 tokens, the shares are (3, 4, 7, 7) with the default 4 heads and (3, 2, 7, 7) with 2 heads."""
    ids = np.arange(21, dtype=np.uint16).reshape(3, 7) % VOCAB
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    model.forward(ids)
    assert model.attention.shares.shape == (3, 4, 7, 7)
    model = GPT(Config(vocab_size=VOCAB, n_head=2), np.random.default_rng(0))
    model.forward(ids)
    assert model.attention.shares.shape == (3, 2, 7, 7)


def test_d_model_must_divide_by_the_number_of_heads():
    """A model with d_model 6 and 4 heads cannot be made: it raises AssertionError."""
    with pytest.raises(AssertionError):
        GPT(Config(vocab_size=7, d_model=6, n_head=4), np.random.default_rng(0))
