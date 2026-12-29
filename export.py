"""Write docs/data.js and docs/before.js: the real numbers the page shows for every part that is built, after training and before it.

Run it with:  uv run python export.py   (after prepare.py and train.py)
"""

import copy
import inspect
import json
from pathlib import Path

import numpy as np

from prepare import DATA
from train import BATCH_SIZE, CHECKPOINTS, CONTEXT, LEARNING_RATE, MOMENTS, RUN, evaluate, fit
from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.loss import CrossEntropyLoss
from wgpt.mlp import MLP
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD
from wgpt.softmax import softmax
from wgpt.tokenizer import UNKNOWN, Tokenizer

REPO = "https://github.com/Walid-Idrissi-Labs/wGPT/blob/main/"
ROOT = Path(__file__).resolve().parent
SEED = 0                    # the same seed gives the same starting numbers on every run
EXAMPLE = 24                # how many tokens of the training text the page follows through every part
WRITING_SEED = 1            # the luck the model writes with at each moment of its training. With this one no moment draws END, so each writes its full length
COMMON = 36                 # how many of the most common tokens the table of "what follows what" shows. Together they are nearly 99 in 100 of all tokens
LEVELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"    # a chance in that table is written as one of these 64 characters
STEPS = ((1, 1), (3, 1), (10, 1), (1, 10))  # step sizes and how many steps: the page takes these too and must land where we do. With the MLP a bigger step sends the loss too high to compare
WATCHED = (", ", "ve", "On", "qu", "Qu")    # five pairs to follow through the run. In the stories the second character nearly always comes after the first. The first ones are common, the last ones rare


def link(thing):
    """The GitHub address of a class or function, down to its first line."""
    file = Path(inspect.getsourcefile(thing)).resolve().relative_to(ROOT)
    return f"{REPO}{file}#L{inspect.getsourcelines(thing)[1]}"


def count(ids, token, step=2**24):
    """How often a token id appears, counted a slice at a time so the file is never loaded whole."""
    return sum(int((ids[i:i + step] == token).sum()) for i in range(0, len(ids), step))


def follows(ids, size, step=2**22):
    """How often each token comes right after each other one, as a (size, size) table. Counted a slice at a time, like count."""
    table = np.zeros(size * size, dtype=np.int64)
    for i in range(0, len(ids) - 1, step):
        run = ids[i:i + step + 1].astype(np.int64)                         # one token more than the slice, so no pair at an edge is lost
        table += np.bincount(run[:-1] * size + run[1:], minlength=size * size)
    return table.reshape(size, size)


def surprise(counts):
    """The loss of someone who knows these counts by heart and nothing else. Each row holds what came after one thing."""
    share = counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)
    return float(-(counts * np.log(np.where(counts > 0, share, 1))).sum() / counts.sum())


def rounded(array, digits=4):
    """A float array as plain lists for the page. 4 decimals are plenty for a colour."""
    return np.round(array.astype(np.float64), digits).tolist()   # as 64-bit, so the file says 0.0123, not 0.012299999594688416


def largest(array):
    """The size of the largest number in the array. The page colours and scales every number against it."""
    return round(float(np.abs(array).max()), 4)


def as_letters(chances):
    """A table of chances as one string, a character for each. The scale follows the square root, so the small chances keep their detail."""
    levels = np.rint((len(LEVELS) - 1) * np.sqrt(chances)).astype(int).ravel()
    assert np.abs((levels / (len(LEVELS) - 1)) ** 2 - chances.ravel()).max() < 0.016    # read back, no chance is off by more than 1.6 in 100
    return "".join(LEVELS[level] for level in levels)


# ---- text: what prepare.py counted ----
report = json.loads((DATA / "report.json").read_text())["train"]
alphabet = sorted(report["counts"].items(), key=lambda pair: -pair[1])     # most common first
assert sum(n for _, n in alphabet) == report["characters"]                 # the counts and the total agree

# ---- tokenizer and token ids ----
tokenizer = Tokenizer.load(DATA / "vocab.json")
train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")           # read through a memory map
valid = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")
checks = ["Once upon a time", 'She said, "Hello!"\nThen she ran.', "x = 2", "café", "The end.<|endoftext|>Once"]
first = train[:4096]                                                       # more than enough to hold the first story
story = tokenizer.decode(first[:int(np.argmax(first == 0))])               # everything before its end marker
assert len(story) > EXAMPLE, "the first story is missing or shorter than the example"

config = Config(vocab_size=tokenizer.vocab_size)
pairs = follows(train, config.vocab_size)                                  # how often each token follows each other one, over the whole training text

# ---- the training run that train.py kept: the model at each of its moments ----
assert (CHECKPOINTS / f"{RUN}.npz").exists(), "no kept run yet: run train.py first"
run = np.load(CHECKPOINTS / f"{RUN}.npz")
assert run["steps"].tolist() == list(MOMENTS), "the kept run is not the one train.py makes now: run train.py again"


def model_at(moment):
    """The model as it was at one moment of the training run."""
    model = GPT(config, np.random.default_rng(SEED))
    for n, (layer, name) in enumerate(model.parameters()):
        getattr(layer, name)[...] = run[f"table{n}"][moment]               # the copy kept of each table, in the order train.py kept them
    return model


# ---- the run itself, moment by moment: the two losses, what the model wrote then, and what it expected after every token ----
alone = np.arange(config.vocab_size)[:, None]                              # every token as a text of its own, (V, 1): what does the model expect after each?
moments, tables = [], []
for moment, steps in enumerate(run["steps"]):
    then = model_at(moment)
    wrote = then.generate(train[:EXAMPLE], 60, np.random.default_rng(WRITING_SEED))[EXAMPLE:]       # the same seed every time: the same luck, another model
    moments.append([int(steps), round(float(run["train_loss"][moment]), 4), round(float(run["valid_loss"][moment]), 4), wrote.tolist()])
    tables.append(softmax(then.forward(alone)[:, 0]))                      # (V, V): a row for the token before, in it the chance of each token after. This model sees one token, so this table is all it knows
    assert np.allclose(tables[-1][train[0]], softmax(then.forward(train[None, :1])[0, 0]), atol=1e-6)      # asked about every token at once, it says what it says about one alone: here the first of the text
assert all(len(row[3]) == 60 for row in moments), "a moment drew END and wrote less: try another WRITING_SEED"
tables = np.array(tables)                                                  # (moments, V, V)
often = pairs.sum(axis=1)                                                  # how often each token comes before another one in the training text
counted = pairs / np.maximum(often[:, None], 1)                            # the same table counted in the stories: what the model is trying to reach
common = np.argsort(-often, kind="stable")[:COMMON]                        # the most common tokens, most common first
among = np.ix_(common, common)                                             # their rows and their columns
watched = [[a, b, int(often[a]), round(float(counted[a, b]), 4), rounded(tables[:, a, b])]      # the two tokens, how often the first is seen, how often the second then follows it in the stories, and in the model at each moment
           for a, b in (tokenizer.encode(pair).tolist() for pair in WATCHED)]
training = {                                                               # the same for every model the page shows: it tells of the run, not of one moment
    "code": link(fit),
    "facts": [
        ["steps", f"{MOMENTS[-1]:,}"],
        ["pieces of text in a step", str(BATCH_SIZE)],
        ["tokens in a piece", str(CONTEXT)],
        ["tokens read in all", f"{MOMENTS[-1] * BATCH_SIZE * CONTEXT:,}"],
        ["step size", f"{LEARNING_RATE:g}"],
    ],
    "moments": moments,                                                    # steps taken, loss on the training text, loss on unseen text, the tokens written after the example
    "pieces": BATCH_SIZE,                                                  # four numbers for the page to count with: pieces of text in a step,
    "piece": CONTEXT,                                                      # tokens in a piece,
    "tokens": len(train),                                                  # tokens in the training text,
    "stories": report["kept"],                                             # and stories in it
    "common": common.tolist(),                                             # the tokens of the next two tables: their rows, and their columns
    "follows": [as_letters(table[among]) for table in tables],             # what follows what in the model, at each moment
    "counted": as_letters(counted[among]),                                 # and in the stories
    "pairs": watched,
}


def page_at(moment):
    """Everything the page shows, for the model as it was at one moment of the training run."""
    model = model_at(moment)
    embedding, mlp, unembedding = model.embedding, model.mlp, model.unembedding
    trained = int(run["steps"][moment])                                    # how many steps of training this model has behind it

    # ---- the start of the training text, pushed through the model one part at a time ----
    start = train[:EXAMPLE]                                                    # the example: the first tokens of the training text
    vectors = embedding.forward(start)                                         # (T, C): one row of the table per token
    after = vectors + mlp.forward(vectors)                                     # (T, C): the same vectors once the MLP has added to them
    logits = unembedding.forward(after)                                        # (T, V): for each token, a score per possible next token
    assert np.allclose(logits, model.forward(start[None])[0], atol=1e-7)       # the same numbers the model gives in one go
    scores = rounded(logits, 6)                                                # the page turns these into probabilities itself, so more digits

    # ---- the loss: how surprised the model is by the token that really came next ----
    loss = CrossEntropyLoss()
    measure = lambda text: float(loss.forward(model.forward(text[None, :-1]), text[None, 1:]))    # every token but the last is seen, every token but the first is an answer
    held = evaluate(model, valid)                                               # on text it will never train on: the same measurement the training run makes

    # ---- backprop: the blame on every number of the model, for the example ----
    ids, targets = train[None, :EXAMPLE], train[None, 1:EXAMPLE + 1]           # one text, and the same text one token further on
    before = loss.forward(model.forward(ids), targets)
    model.backward(loss.backward())
    size = sum(getattr(layer, name).size for layer, name in model.parameters())
    neuron = int(np.abs(mlp.hidden.bias_grad).argmax())                         # the neuron with the most blame on the example

    # ---- the same model without its MLP: what the neurons add is written into the embedding table, so today it gives the same scores ----
    flat = copy.deepcopy(model)
    flat.embedding.weight = flat.embedding.weight + flat.mlp.forward(flat.embedding.weight)
    flat.mlp.out.weight[...], flat.mlp.out.bias[...] = 0, 0                    # its MLP adds nothing from now on, and loss_after never moves it
    assert np.allclose(flat.forward(ids), model.forward(ids), atol=1e-5)

    # ---- the optimizer: real steps on the example ----
    def loss_after(rate, steps, start=model):
        """The loss on the example after so many steps of this size, starting from this model, or from the one without its MLP."""
        trial = copy.deepcopy(start)                                       # so that the model itself stays as it is
        tables = trial.parameters()
        optimizer = SGD(tables if start is model else [tables[0], *tables[-2:]], rate)     # without its MLP, the embedding and the unembedding are all there is to move
        for _ in range(steps):
            loss.forward(trial.forward(ids), targets)
            trial.backward(loss.backward())
            optimizer.step()
        return float(loss.forward(trial.forward(ids), targets))

    return {
        "trained": trained,                                                # not a part: which model this page shows
        "text": {
            "code": REPO + "prepare.py",
            "facts": [
                ["stories", f"{report['kept']:,}"],
                ["characters", f"{report['characters']:,}"],
                ["distinct characters", str(len(alphabet))],
                ["stories dropped while cleaning", str(report["dropped"])],
            ],
            "alphabet": alphabet,
            "start": story,                                                    # the first story of the training text
            "example": EXAMPLE,                                                # its first tokens are the example the page follows
        },
        "tokenizer": {
            "code": link(Tokenizer),
            "facts": [
                ["vocabulary size", str(tokenizer.vocab_size)],
                ["characters", str(tokenizer.vocab_size - 2)],
                ["special tokens", "2"],
            ],
            "tokens": tokenizer.tokens,                                        # the index is the id
            "checks": [[text, tokenizer.encode(text).tolist()] for text in checks],   # the page's tokenizer must agree
        },
        "ids": {
            "code": link(Tokenizer.encode),
            "facts": [
                ["tokens in the training text", f"{len(train):,}"],
                ["tokens in the unseen text", f"{len(valid):,}"],
                ["unknown tokens in the unseen text", str(count(valid, tokenizer.tokens.index(UNKNOWN)))],
            ],
            "sample": [[tokenizer.tokens[i], int(i)] for i in train[:60]],
        },
        "embedding": {
            "code": link(Embedding),
            "facts": [
                ["rows, one per token", str(config.vocab_size)],
                ["numbers per token", str(config.d_model)],
                ["numbers in the table", f"{embedding.weight.size:,}"],
            ],
            "scale": largest(embedding.weight),
            "table": rounded(embedding.weight, 6),                             # (V, C): one row per token. 6 decimals, because the page does its own sums with these
        },
        "vectors": {
            "code": link(Embedding.forward),
            "facts": [
                ["tokens shown", str(len(start))],
                ["numbers per token", str(config.d_model)],
                ["numbers in all", f"{vectors.size:,}"],
            ],
            "sheets": 2,                                                       # of the "vectors" sheets in the drawing, two exist so far: before the MLP and after it
            "scale": largest(embedding.weight),                                # the same range as the table the vectors come from
            "tokens": start.tolist(),
            "table": rounded(vectors, 6),                                      # (T, C): one row per token of the text, as exact as the table they come from
            "after": rounded(after, 6),                                        # (T, C): the second sheet, the same rows once the MLP has added to them
        },
        "mlp": {
            "code": link(MLP),
            "facts": [
                ["numbers in", str(config.d_model)],
                ["neurons", str(mlp.hidden.bias.size)],
                ["numbers out, added to the vector", str(config.d_model)],
                ["numbers to learn", f"{sum(getattr(layer, name).size for layer, name in mlp.parameters()):,}"],
            ],
            "sheets": 1,                                                       # of the MLP blocks in the drawing, only the first exists so far
            "hidden": {"weight": rounded(mlp.hidden.weight, 6), "bias": rounded(mlp.hidden.bias, 6)},     # (C, 4C) and (4C,): for each neuron, the weights it reads the vector with, and its bias
            "out": {"weight": rounded(mlp.out.weight, 6), "bias": rounded(mlp.out.bias, 6)},              # (4C, C) and (C,): for each neuron, what it adds to the vector when it fires
        },
        "unembedding": {
            "code": link(Linear),
            "facts": [
                ["numbers in", str(config.d_model)],
                ["scores out", str(config.vocab_size)],
                ["weights", f"{unembedding.weight.size:,}"],
                ["biases", str(unembedding.bias.size)],
            ],
            "scale": largest(unembedding.weight),
            "weight": rounded(unembedding.weight, 6),                          # (C, V): one column per token. 6 decimals, like the table above
            "bias": rounded(unembedding.bias, 6),                              # (V,)
        },
        "logits": {
            "code": link(GPT.forward),
            "facts": [
                ["tokens shown", str(len(start))],
                ["scores per token", str(config.vocab_size)],
                ["scores in all", f"{logits.size:,}"],
            ],
            "scale": largest(logits),
            "tokens": start.tolist(),
            "table": scores,                                                   # (T, V): one row of scores per token of the text
        },
        "softmax": {
            "code": link(softmax),
            "facts": [
                ["scores in", str(config.vocab_size)],
                ["probabilities out", str(config.vocab_size)],
                ["numbers to learn", "0"],
            ],
            "checks": [[t, warmth, rounded(softmax(np.array(scores[t]), warmth), 6)]          # the page has a softmax of its own, for its slider:
                       for t, warmth in [(1, 1), (1, 0.01), (5, 0.003), (23, 2)]],            # it must agree on these tokens and temperatures
        },
        "probabilities": {
            "code": link(softmax),
            "facts": [
                ["tokens shown", str(len(start))],
                ["probabilities per token", str(config.vocab_size)],
                ["they add up to", "100%"],
                [f"one in {config.vocab_size}", f"{1 / config.vocab_size:.2%}"],
            ],
        },
        "loss": {
            "code": link(CrossEntropyLoss),
            "facts": [
                ["loss on the example", f"{measure(train[:EXAMPLE + 1]):.4f}"],
                ["loss on unseen text", f"{held:.4f}"],
                ["loss with no idea at all", f"{np.log(config.vocab_size):.4f}"],
                ["numbers to learn", "0"],
            ],
            "targets": train[1:EXAMPLE + 1].tolist(),                          # the token that really came after each token of the example
            "levels": [                                                        # what the number means: this model, then someone who knows only so much
                [f"wGPT after {trained:,} steps of training" if trained else "wGPT before any training", round(held, 4)],
                ["no idea: every token equally likely", round(float(np.log(config.vocab_size)), 4)],
                ["knowing how common each token is", round(surprise(pairs.sum(axis=0)), 4)],
                ["knowing what tends to follow each token", round(surprise(pairs), 4)],
            ],
            # the page works the loss out itself. On these texts it must agree: the tokens seen, the tokens that came, the loss
            "checks": [[text[:-1].tolist(), text[1:].tolist(), round(measure(text), 6)]
                       for text in (train[:EXAMPLE + 1], train[5000:5000 + EXAMPLE + 1], valid[3000:3000 + EXAMPLE + 1])],
        },
        "backprop": {
            "code": link(GPT.backward),
            "facts": [
                ["numbers in the model", f"{size:,}"],
                ["passes backwards", "1"],
                ["runs of the model to find it by trying", f"{2 * size:,}"],   # each number nudged up once and down once
                ["rows of the embedding table with any blame", f"{int(embedding.weight_grad.any(axis=1).sum())} of {config.vocab_size}"],
            ],
            "step": [round(float(before), 4), round(loss_after(1, 1), 4)],       # the loss on the example now, and after one step of size 1
            # the page works the blame out itself. It must agree on all biases, on the weights of one token, on the row of another, and on the weights into and out of one neuron
            "checks": [["bias", 0, rounded(unembedding.bias_grad, 6)],
                       ["weights", int(targets[0, 1]), rounded(unembedding.weight_grad[:, targets[0, 1]], 6)],
                       ["rows", int(ids[0, 1]), rounded(embedding.weight_grad[ids[0, 1]], 6)],
                       ["hidden", neuron, rounded(mlp.hidden.weight_grad[:, neuron], 6)], ["hidden bias", 0, rounded(mlp.hidden.bias_grad, 6)],
                       ["out", neuron, rounded(mlp.out.weight_grad[neuron], 6)], ["out bias", 0, rounded(mlp.out.bias_grad, 6)]],
        },
        "optimizer": {
            "code": link(SGD),
            "facts": [
                ["numbers it moves in one step", f"{size:,}"],
                ["its only setting", "the step size"],
                ["numbers of its own to learn", "0"],
            ],
            "least": round(surprise(follows(train[:EXAMPLE + 1], config.vocab_size)), 4),      # the least this model can reach on the example: it sees one token
            # the page takes real steps with a copy of the model. It must land where ours does: the step size, how many steps, the loss after them
            "checks": [[rate, steps, round(loss_after(rate, steps), 6)] for rate, steps in STEPS],
            "without": [[rate, steps, round(loss_after(rate, steps, flat), 6)] for rate, steps in STEPS],      # the same steps for the model without its MLP: the page shows the two side by side
        },
        "training": training,
        "next": {
            "code": link(GPT.generate),
            "facts": [
                ["tokens to choose from", str(config.vocab_size)],
                ["drawn per round", "1"],
            ],
            # the page writes with a copy of the model. From the same random points it must write what ours writes, and stop at END too: the points, the tokens
            "checks": [[np.random.default_rng(seed).random(40).tolist(),       # rng.choice takes one such point for each token it draws
                        model.generate(start, 40, np.random.default_rng(seed))[EXAMPLE:].tolist()] for seed in (0, 1, 2)],
        },
    }


for file, constant, moment in (("docs/data.js", "DATA", -1), ("docs/before.js", "BEFORE", 0)):     # the trained model, and the model as it started
    page = page_at(moment)
    with open(file, "w") as out:
        out.write("// Written by export.py from the real data. Do not edit by hand.\n")
        parts = [f" {json.dumps(name)}: {json.dumps(part)}" for name, part in page.items()]    # one part per line
        out.write(f"const {constant} = {{\n" + ",\n".join(parts) + "\n};\n")
    print(f"wrote {file} for:", ", ".join(name for name in page if name != "trained"))
