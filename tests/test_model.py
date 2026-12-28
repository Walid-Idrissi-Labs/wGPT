"""Tests for the GPT model: config defaults, table shapes, the embedding start, forward through the embedding, MLP and unembedding, position rules, and generate."""

import numpy as np

from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.mlp import MLP
from wgpt.model import GPT, Config

VOCAB, D = 87, 64


def test_config_defaults_and_override():
    """d_model defaults to 64; an explicit d_model is kept and sets the table sizes, the MLP included."""
    assert Config(vocab_size=VOCAB).d_model == 64
    small = Config(vocab_size=VOCAB, d_model=16)
    assert small.d_model == 16
    model = GPT(small, np.random.default_rng(0))
    assert model.embedding.weight.shape == (VOCAB, 16)
    assert model.unembedding.weight.shape == (16, VOCAB)
    assert model.mlp.hidden.weight.shape == (16, 64)
    assert model.mlp.out.weight.shape == (64, 16)


def test_table_shapes_for_default_config():
    """embedding.weight is (87, 64); unembedding is (64, 87) and (87,); the MLP hidden layer is (64, 256) and (256,), its out layer (256, 64) and (64,)."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    assert model.embedding.weight.shape == (VOCAB, D)
    assert model.unembedding.weight.shape == (D, VOCAB)
    assert model.unembedding.bias.shape == (VOCAB,)
    assert model.mlp.hidden.weight.shape == (64, 256)
    assert model.mlp.hidden.bias.shape == (256,)
    assert model.mlp.out.weight.shape == (256, 64)
    assert model.mlp.out.bias.shape == (64,)


def test_embedding_table_matches_a_plain_embedding():
    """The first thing built from the rng is the embedding table, equal to Embedding(87, 64, default_rng(0))."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    alone = Embedding(VOCAB, D, np.random.default_rng(0))
    np.testing.assert_array_equal(model.embedding.weight, alone.weight)


def test_forward_shape_and_formula():
    """Logits for (2, 5) ids are (2, 5, 87) float32 and equal embedding, then the MLP added on top, then unembedding."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    logits = model.forward(ids)
    assert logits.shape == (2, 5, VOCAB)
    assert logits.dtype == np.float32
    x = model.embedding.weight[ids]
    fired = np.maximum(x @ model.mlp.hidden.weight + model.mlp.hidden.bias, 0)
    x = x + (fired @ model.mlp.out.weight + model.mlp.out.bias)
    expected = x @ model.unembedding.weight + model.unembedding.bias
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-7)


def test_forward_matches_a_plain_loop_on_a_tiny_float64_model():
    """On a float64 model with vocab 7 and d_model 3 (12 neurons), forward equals a plain loop over each position, and some neurons fire while others stay silent."""
    rng = np.random.default_rng(11)
    model = GPT(Config(vocab_size=7, d_model=3), rng)
    for layer, name in model.parameters():
        setattr(layer, name, rng.standard_normal(getattr(layer, name).shape))
    ids = np.array([[1, 4, 1, 6, 0], [2, 2, 5, 3, 4]])
    table = model.embedding.weight
    w1, b1 = model.mlp.hidden.weight, model.mlp.hidden.bias
    w2, b2 = model.mlp.out.weight, model.mlp.out.bias
    u, c = model.unembedding.weight, model.unembedding.bias
    expected = np.zeros((2, 5, 7))
    fired, silent = 0, 0
    for b in range(2):
        for t in range(5):
            x = table[ids[b, t]]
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
    assert fired > 0 and silent > 0
    np.testing.assert_allclose(model.forward(ids), expected, rtol=1e-12, atol=1e-12)


def test_mlp_adds_to_the_vector_and_does_not_replace_it():
    """With the MLP output set to 0 the logits equal the plain embedding-then-unembedding formula, and with the MLP they differ from it."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[1, 4, 86, 0, 7], [3, 3, 50, 12, 9]], dtype=np.uint16)
    plain = model.embedding.weight[ids] @ model.unembedding.weight + model.unembedding.bias
    assert not np.allclose(model.forward(ids), plain, rtol=1e-5, atol=1e-7)
    model.mlp.out.weight[...] = 0
    model.mlp.out.bias[...] = 0
    np.testing.assert_allclose(model.forward(ids), plain, rtol=1e-5, atol=1e-7)


def test_model_tables_are_made_in_order_embedding_unembedding_then_mlp():
    """GPT(Config(vocab_size=87)) from default_rng(0) has the same tables as Embedding, Linear and MLP made in that order from one default_rng(0)."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    rng = np.random.default_rng(0)
    embedding = Embedding(VOCAB, D, rng)
    unembedding = Linear(D, VOCAB, rng)
    mlp = MLP(D, rng)
    np.testing.assert_array_equal(model.embedding.weight, embedding.weight)
    np.testing.assert_array_equal(model.unembedding.weight, unembedding.weight)
    np.testing.assert_array_equal(model.unembedding.bias, unembedding.bias)
    np.testing.assert_array_equal(model.mlp.hidden.weight, mlp.hidden.weight)
    np.testing.assert_array_equal(model.mlp.hidden.bias, mlp.hidden.bias)
    np.testing.assert_array_equal(model.mlp.out.weight, mlp.out.weight)
    np.testing.assert_array_equal(model.mlp.out.bias, mlp.out.bias)


def test_each_position_depends_only_on_its_own_token():
    """The same id gives the same logits at two positions; changing one id changes only that position."""
    model = GPT(Config(vocab_size=VOCAB), np.random.default_rng(0))
    ids = np.array([[5, 9, 5, 2]], dtype=np.uint16)
    base = model.forward(ids)
    # close, not identical: a maths library may add up two rows of one product in a different order
    np.testing.assert_allclose(base[0, 0], base[0, 2], rtol=0, atol=1e-7)

    changed = ids.copy()
    changed[0, 1] = 40
    out = model.forward(changed)
    assert not np.array_equal(out[0, 1], base[0, 1])
    np.testing.assert_array_equal(out[0, [0, 2, 3]], base[0, [0, 2, 3]])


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


def test_generate_draws_follow_the_probabilities():
    """With scores fixed to log(0.7, 0.2, 0.1), each token's share of 3000 new ones is within 0.03 of its probability."""
    model = GPT(Config(vocab_size=4, d_model=4), np.random.default_rng(0))
    model.unembedding.weight[:] = 0
    model.unembedding.bias[:] = [-100, *np.log([0.7, 0.2, 0.1])]        # END practically never comes, or it would stop the draws
    out = model.generate(np.array([1]), 3000, np.random.default_rng(4))
    shares = np.bincount(out[1:], minlength=4)[1:] / 3000
    assert np.all(np.abs(shares - [0.7, 0.2, 0.1]) < 0.03)


def test_generate_stops_at_end():
    """Drawing END (id 0) stops the writing and END is kept. count is the limit, and an END already in the prompt stops nothing."""
    model = GPT(Config(vocab_size=4, d_model=4), np.random.default_rng(0))
    model.embedding.weight[:] = 100 * np.eye(4)
    model.unembedding.weight[:] = np.roll(np.eye(4), 1, axis=1)         # after 1 always comes 2, after 2 comes 3, after 3 END, after END 1
    write = lambda prompt, count: model.generate(np.array(prompt), count, np.random.default_rng(0)).tolist()
    assert write([1], 20) == [1, 2, 3, 0]
    assert write([1], 2) == [1, 2, 3]
    assert write([3, 0], 20) == [3, 0, 1, 2, 3, 0]
