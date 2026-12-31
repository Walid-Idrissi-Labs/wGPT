"""Write docs/data.js and docs/before.js: the real numbers the page shows for every part that is built, after training and before it.

Run it with:  uv run python export.py   (after prepare.py and train.py)
"""

import copy
import inspect
import json
from pathlib import Path

import numpy as np

from prepare import DATA
from train import BATCH_SIZE, CHECKPOINTS, CONTEXT, LEARNING_RATE, MAX_NORM, MOMENTS, N_HEAD, RUN, evaluate, fit
from wgpt.attention import Attention
from wgpt.embedding import Embedding
from wgpt.linear import Linear
from wgpt.loss import CrossEntropyLoss
from wgpt.mlp import MLP
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD, clip_grad_norm
from wgpt.softmax import softmax
from wgpt.tokenizer import UNKNOWN, Tokenizer

REPO = "https://github.com/Walid-Idrissi-Labs/wGPT/blob/main/"
ROOT = Path(__file__).resolve().parent
SEED = 0                    # the same seed gives the same starting numbers on every run
EXAMPLE = 24                # how many tokens of the training text the page follows through every part
WRITING_SEED = 1            # the luck the model writes with at each moment of its training. With this one no moment draws END, so each writes its full length
COMMON = 36                 # how many of the most common tokens the table of "what follows what" has a column for. Together they are nearly 99 in 100 of all tokens
ROWS = 24                   # and how many of them it has a row for, the most common first: almost 95 in 100
LEVELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"    # a chance in that table, or a share of attention, is written as one of these 64 characters
STEPS = ((0.1, 1), (0.1, 10), (0.3, 1), (1, 1))     # step sizes and how many steps: the page takes these too and must land where we do. One text alone gives a far longer blame than a batch of training, so on the example even these are big steps
PIECES = 1_563              # how many pieces of the unseen text each moment of the run is measured on: the same ones evaluate reads for the loss
BACK = 16                   # how far back the looks of attention are followed: at the token itself, and at the 15 before it
NEAR = 8                    # what counts as near: the token itself and the 7 before it
TRIED = (1, 2, 4, 8)        # the numbers of heads a whole run was made with, to choose from. train.py keeps each run under its own name: heads-1, heads-2, ...
COST = {1: 0.8, 2: 1, 4: 1.4, 8: 2.2}     # how long a step of training takes with so many heads, with 2 heads as 1. Measured three times over, with nothing else running
LUCK = 0.024                # how far apart three runs came to lie that differ only in their random start: the model with one head, on unseen text after 31,623 steps (1.2448, 1.2560 and 1.2690). One run cannot tell apart what differs by less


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
    """A table of numbers from 0 to 1 as one string, a character for each. The scale follows the square root, so the small ones keep their detail."""
    levels = np.rint((len(LEVELS) - 1) * np.sqrt(chances)).astype(int).ravel()
    assert np.abs((levels / (len(LEVELS) - 1)) ** 2 - chances.ravel()).max() < 0.016    # read back, none is off by more than 1.6 in 100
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

config = Config(vocab_size=tokenizer.vocab_size, context=CONTEXT, n_head=N_HEAD)
pairs = follows(train, config.vocab_size)                                  # how often each token follows each other one, over the whole training text

# ---- the training run that train.py kept: the model at each of its moments ----
assert (CHECKPOINTS / f"{RUN}.npz").exists(), "no kept run yet: run train.py first"
run = np.load(CHECKPOINTS / f"{RUN}.npz")
assert run["steps"].tolist() == list(MOMENTS), "the kept run is not the one train.py makes now: run train.py again"


def model_at(moment, kept=run, heads=N_HEAD):
    """The model as it was at one moment of a training run: the run the page shows, unless another kept run is given, with its number of heads."""
    model = GPT(Config(vocab_size=config.vocab_size, context=CONTEXT, n_head=heads), np.random.default_rng(SEED))
    for n, (layer, name) in enumerate(model.parameters()):
        getattr(layer, name)[...] = kept[f"table{n}"][moment]              # the copy kept of each table, in the order train.py kept them
    return model


# ---- what a model does on unseen text ----
unseen = np.array(valid[:PIECES * CONTEXT + 1])
read, came = unseen[:-1].reshape(PIECES, CONTEXT), unseen[1:].reshape(PIECES, CONTEXT)     # (pieces, T): what the model reads, and the token that came after each one


def on_unseen(model):
    """A model reads the unseen pieces. Gives what it expects after each token (V, V), its loss at each place of a piece (T,), and where each of its heads looks (H, BACK)."""
    after = np.zeros((config.vocab_size, config.vocab_size))               # after[a, b]: the chance the model gave to b after a, added up over every place where a stands
    surprise_at = np.zeros(CONTEXT)                                        # its surprise at the token that came, added up for each place in a piece
    look = np.zeros((model.attention.n_head, BACK))                        # for each head, the share of attention a token gave to itself, to the token before it, to the one before that, ...
    for i in range(0, PIECES, BATCH_SIZE):                                 # a batch of pieces at a time, so it needs little memory
        x, y = read[i:i + BATCH_SIZE], came[i:i + BATCH_SIZE]              # (B, T)
        chances = softmax(model.forward(x))                                # (B, T, V)
        for token in range(config.vocab_size):
            after[token] += chances[x == token].sum(axis=0)                # (V,): what it expected at every place where this token stands
        right = np.take_along_axis(chances, y[..., None], axis=-1)         # (B, T, 1): at each place, the chance it gave to the token that came
        surprise_at -= np.log(right[..., 0]).sum(axis=0)                   # (T,)
        for t in range(BACK - 1, CONTEXT):                                 # the places with at least 15 tokens before them
            recent = model.attention.shares[:, :, t, t - BACK + 1:t + 1]   # (B, H, BACK): what the token at place t takes, in each head, from the tokens up to it, itself last
            look += recent[:, :, ::-1].sum(axis=0)                         # turned round: itself first, then one back, two back, ...
    expects = after / np.maximum(after.sum(axis=1, keepdims=True), 1)      # (V, V): a row for the token before, in it the chance of each token after, on average. The chances at one place add up to 1, so a row of `after` adds up to how often its token stands in the text
    by_place = surprise_at / PIECES                                        # (T,): the loss at each place of a piece. At place 0 the model has one token to go on, at place 127 it has 128
    return expects, by_place, look / (PIECES * (CONTEXT - BACK + 1))       # the looks on average


# ---- the run itself, moment by moment: the two losses, what the model wrote then, and what it did on unseen text and on the example ----
moments, tables, looks, example = [], [], [], []
for moment, steps in enumerate(run["steps"]):
    then = model_at(moment)
    wrote = then.generate(train[:EXAMPLE], 60, np.random.default_rng(WRITING_SEED))[EXAMPLE:]       # the same seed every time: the same luck, another model
    moments.append([int(steps), round(float(run["train_loss"][moment]), 4), round(float(run["valid_loss"][moment]), 4), wrote.tolist()])

    expects, by_place, look = on_unseen(then)
    tables.append(expects)
    looks.append(look)
    assert abs(by_place.mean() - run["valid_loss"][moment]) < 1e-4         # all places together give the loss that train.py kept for this moment

    chances = softmax(then.forward(train[None, :EXAMPLE]))[0]              # (T, V): the example, read by the model of this moment
    sure = chances[np.arange(EXAMPLE), train[1:EXAMPLE + 1]]               # (T,): the chance it gave to each token that really came
    example.append([rounded(sure), [as_letters(head) for head in then.attention.shares[0]]])     # and for each head (T, T), who took how much from whom: row t is token t
assert all(len(row[3]) == 60 for row in moments), "a moment drew END and wrote less: try another WRITING_SEED"

# ---- the number of heads: the same run made with other numbers of heads, for those that were kept ----
tried = []
for heads in TRIED:
    if not (CHECKPOINTS / f"heads-{heads}.npz").exists():
        continue                                                           # a run that was never made here is left out of the comparison
    other = np.load(CHECKPOINTS / f"heads-{heads}.npz")
    last_place = []                                                        # at each moment, the loss at the last place of a piece: the place no later token ever looks back at
    for moment in range(len(other["steps"])):
        _, its_places, its_looks = on_unseen(model_at(moment, other, heads))
        assert abs(its_places.mean() - other["valid_loss"][moment]) < 1e-4     # the kept run read with its own number of heads gives its kept loss. With another number it would not
        last_place.append(its_places[-1])
    tried.append({"heads": heads,
                  "cost": COST[heads],
                  "loss": rounded(other["valid_loss"]),                    # on unseen text, at each moment of the run
                  "last": rounded(np.array(last_place)),
                  "near": rounded(its_looks[:, :NEAR].sum(axis=1))})       # `its_looks` is left from the last moment: at the end of the run, for each head, how much of its attention goes to the nearest tokens
tables = np.array(tables)                                                  # (moments, V, V)
often = pairs.sum(axis=1)                                                  # how often each token comes before another one in the training text
counted = pairs / np.maximum(often[:, None], 1)                            # the same table counted in the stories: what the model is trying to reach
common = np.argsort(-often, kind="stable")[:COMMON]                        # the most common tokens, most common first
among = np.ix_(common[:ROWS], common)                                      # the rows and the columns of the table: what came last, and what comes next
training = {                                                               # the same for every model the page shows: it tells of the run, not of one moment
    "code": link(fit),
    "facts": [
        ["steps", f"{MOMENTS[-1]:,}"],
        ["pieces of text in a step", str(BATCH_SIZE)],
        ["tokens in a piece", str(CONTEXT)],
        ["tokens read in all", f"{MOMENTS[-1] * BATCH_SIZE * CONTEXT:,}"],
        ["step size", f"{LEARNING_RATE:g}"],
        ["cap on the length of the blame", f"{MAX_NORM:g}"],
    ],
    "moments": moments,                                                    # steps taken, loss on the training text, loss on unseen text, the tokens written after the example
    "pieces": BATCH_SIZE,                                                  # four numbers for the page to count with: pieces of text in a step,
    "piece": CONTEXT,                                                      # tokens in a piece,
    "tokens": len(train),                                                  # tokens in the training text,
    "stories": report["kept"],                                             # and stories in it
    "common": common.tolist(),                                             # the tokens of the next two tables: one column for each, and a row for each of the first 24
    "follows": [as_letters(table[among]) for table in tables],             # what follows what in the model, at each moment: what it expected after a token, on average over the unseen text
    "counted": as_letters(counted[among]),                                 # and in the stories
    "places": rounded(by_place),                                           # the loss at each place of a piece of unseen text, for the model at the end of the run
    "looks": [rounded(row) for row in looks],                              # at each moment and for each head, how much attention a token gives to itself, and to each of the 15 tokens before it
    "example": example,                                                    # at each moment, the example: the chance given to each token that came, and the shares of attention of each head as letters
    "tried": tried,                                                        # the runs with other numbers of heads, beside this one: what the number of heads was chosen from
    "luck": LUCK,                                                          # and how much of a difference between two of them is luck
}


def round_of(model, start, most=3_000):
    """What a model writes when it always takes the likeliest token. Sooner or later it reads the same tokens a second time, and from there on it goes round for ever: this gives one round, as text. "" if it draws END first, or goes on too long without a round."""
    text, read_at = list(start), {}
    for _ in range(most):
        recent = tuple(text[-CONTEXT:])                                    # what the model reads: the same tokens always lead to the same next one
        if len(text) >= CONTEXT and recent in read_at:
            around = tokenizer.decode(np.array(text[read_at[recent]:]))    # everything written since it first read just this
            line = around.find("\n") + 1                                   # the page quotes its first words, so it begins where a line begins, if it has one
            return around[line:] + around[:line]
        read_at[recent] = len(text)
        token = int(model.forward(np.array(recent)[None])[0, -1].argmax())
        if token == 0:
            return ""
        text.append(token)
    return ""


def page_at(moment):
    """Everything the page shows, for the model as it was at one moment of the training run."""
    model = model_at(moment)
    embedding, position, attention, mlp, unembedding = model.embedding, model.position, model.attention, model.mlp, model.unembedding
    trained = int(run["steps"][moment])                                    # how many steps of training this model has behind it

    # ---- the start of the training text, pushed through the model one part at a time ----
    start = train[:EXAMPLE]                                                    # the example: the first tokens of the training text
    vectors = embedding.forward(start) + position.forward(np.arange(EXAMPLE))  # (T, C): for each token, its row of the embedding table plus the row of its place
    attended = vectors + attention.forward(vectors[None])[0]                   # (T, C): the same vectors once attention has added to them. It works on a batch of texts, so the example goes in as a batch of one
    shares = attention.shares[0]                                               # (H, T, T): in each head, how much each token took from each token. Row t is token t
    after = attended + mlp.forward(attended)                                   # (T, C): and once the MLP has added to them too
    logits = unembedding.forward(after)                                        # (T, V): for each token, a score per possible next token
    assert np.allclose(logits, model.forward(start[None])[0], atol=1e-7)       # the same numbers the model gives in one go
    scores = rounded(logits, 6)                                                # the page turns these into probabilities itself, so more digits

    # ---- the loss: how surprised the model is by the token that really came next ----
    loss = CrossEntropyLoss()
    measure = lambda text: float(loss.forward(model.forward(text[None, :-1]), text[None, 1:]))    # every token but the last is seen, every token but the first is an answer
    held = evaluate(model, valid)                                               # on text it will never train on: the same measurement the training run makes

    def loss_without(head):
        """The loss on unseen text with one head switched off: what it brings back is left out of what attention adds."""
        other = copy.deepcopy(model)                                       # so that the model itself stays as it is
        own = config.d_model // config.n_head                              # how many numbers of the mix are this head's
        other.attention.out.weight[head * own:(head + 1) * own] = 0        # `out` reads them through these rows of its weights
        return evaluate(other, valid)

    # ---- backprop: the blame on every number of the model, for the example ----
    ids, targets = train[None, :EXAMPLE], train[None, 1:EXAMPLE + 1]           # one text, and the same text one token further on
    before = loss.forward(model.forward(ids), targets)
    model.backward(loss.backward())
    size = sum(getattr(layer, name).size for layer, name in model.parameters())
    neuron = int(np.abs(mlp.hidden.bias_grad).argmax())                         # the neuron with the most blame on the example
    lengths = [float(np.sqrt((getattr(layer, name + "_grad") ** 2).sum())) for layer, name in model.parameters()]     # how long the blame on each table is: the root of the sum of its squares
    length = clip_grad_norm(model.parameters(), np.inf)                         # and on all the tables together. With no cap, clip_grad_norm only measures
    layers = (("query", attention.query), ("key", attention.key), ("value", attention.value), ("out", attention.out))     # the four layers of attention, by the names they have there
    firsts = range(0, config.d_model, config.d_model // config.n_head)         # the first number of each head: 0, 16, 32 and 48 with four heads

    # ---- the optimizer: real steps on the example ----
    def loss_after(rate, steps, cap=MAX_NORM):
        """The loss on the example after so many steps of this size, taken as train.py takes them: a blame longer than the cap is shortened to it first."""
        trial = copy.deepcopy(model)                                       # so that the model itself stays as it is
        optimizer = SGD(trial.parameters(), rate)
        for _ in range(steps):
            loss.forward(trial.forward(ids), targets)
            trial.backward(loss.backward())
            clip_grad_norm(trial.parameters(), cap)
            optimizer.step()
        return float(loss.forward(trial.forward(ids), targets))

    cases = STEPS if length > MAX_NORM else STEPS + ((10, 3),)             # where the blame is shorter than the cap none of those steps is cut, so one more: three steps big enough for the cap to act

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
        "position": {
            "code": link(GPT.forward),
            "facts": [
                ["rows, one per place", str(config.context)],
                ["numbers per place", str(config.d_model)],
                ["numbers in the table", f"{position.weight.size:,}"],
            ],
            "table": rounded(position.weight, 6),                              # (128, C): one row per place in the text, as exact as the embedding table. It is added to the row of the token that stands there
        },
        "vectors": {
            "code": link(GPT.forward),
            "facts": [
                ["tokens shown", str(len(start))],
                ["numbers per token", str(config.d_model)],
                ["numbers in all", f"{vectors.size:,}"],
            ],
            "sheets": 2,                                                       # of the "vectors" sheets in the drawing, two exist so far: before attention and the MLP, and after them
            "scale": largest(vectors),
            "tokens": start.tolist(),
            "table": rounded(vectors, 6),                                      # (T, C): one row per token of the text, what it is plus where it stands. As exact as the tables they come from
            "attended": rounded(attended, 6),                                  # (T, C): the same rows once attention has added to them. No sheet of its own: it is what the MLP reads
            "after": rounded(after, 6),                                        # (T, C): the second sheet, the same rows once the MLP has added to them too
        },
        "attention": {
            "code": link(Attention),
            "facts": [
                ["numbers in", str(config.d_model)],
                ["numbers out, added to the vector", str(config.d_model)],
                ["heads", str(config.n_head)],
                ["numbers of a query in each head", str(config.d_model // config.n_head)],
                ["a token looks at", "itself and the tokens before it"],
                ["numbers to learn", f"{sum(getattr(layer, name).size for layer, name in attention.parameters()):,}"],
            ],
            "sheets": 1,                                                       # of the attention blocks in the drawing, only the first exists so far
            # its four layers, each (C, C) and (C,): the weights and the biases that make the query, the key and the value of a token, and those that turn the mix it took into what is added to it
            **{name: {"weight": rounded(layer.weight, 6), "bias": rounded(layer.bias, 6)} for name, layer in layers},
            "shares": rounded(shares, 6),                                      # (H, T, T): for the example and for each head, how much each token takes from each one. Row t is token t, and adds up to 1. The page works them out itself and must agree
            "without": [round(loss_without(head), 4) for head in range(config.n_head)],    # the loss on unseen text with each head switched off in turn: what the model loses without it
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
                ["rows of the position table with any blame", f"{int(position.weight_grad.any(axis=1).sum())} of {config.context}"],
                ["length of the whole blame", f"{length:.4f}"],
            ],
            "step": [round(float(before), 4), STEPS[0][0], round(loss_after(*STEPS[0]), 4)],     # the loss on the example now, the size of a small step, and the loss after one such step
            "lengths": [round(one, 6) for one in lengths],                     # how long the blame on each of the 16 tables is, in the order of GPT.parameters(). The page must find the same
            # the page works the blame out itself. It must agree on all biases, on the weights of one token, on the row of another and the row of a place, on the weights into and out of one neuron,
            # and in each layer of attention on its biases and on the weights that make the first number of each head
            "checks": [["bias", 0, rounded(unembedding.bias_grad, 6)],
                       ["weights", int(targets[0, 1]), rounded(unembedding.weight_grad[:, targets[0, 1]], 6)],
                       ["rows", int(ids[0, 1]), rounded(embedding.weight_grad[ids[0, 1]], 6)],
                       ["places", 1, rounded(position.weight_grad[1], 6)],
                       ["hidden", neuron, rounded(mlp.hidden.weight_grad[:, neuron], 6)], ["hidden bias", 0, rounded(mlp.hidden.bias_grad, 6)],
                       ["out", neuron, rounded(mlp.out.weight_grad[neuron], 6)], ["out bias", 0, rounded(mlp.out.bias_grad, 6)],
                       *([f"attention {name}", number, rounded(layer.weight_grad[:, number], 6)] for name, layer in layers for number in firsts),
                       *([f"attention {name} bias", 0, rounded(layer.bias_grad, 6)] for name, layer in layers)],
        },
        "optimizer": {
            "code": link(SGD),
            "facts": [
                ["numbers it can move in one step", f"{size:,}"],
                ["its settings", "the step size, and the cap"],
                ["numbers of its own to learn", "0"],
            ],
            "cap": MAX_NORM,                                                   # a blame longer than this, all tables together, is shortened to it before the step
            # the page takes real steps with a copy of the model. It must land where ours does: the step size, how many steps, the loss after them
            "checks": [[rate, steps, round(loss_after(rate, steps), 6)] for rate, steps in cases],
            "uncapped": [[rate, steps, round(loss_after(rate, steps, np.inf), 6)] for rate, steps in cases],   # the same steps with no cap: the blame is used as long as it is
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
            "round": round_of(model, start),                                   # what it ends up writing over and over when it always takes the likeliest token
        },
    }


for file, constant, moment in (("docs/data.js", "DATA", -1), ("docs/before.js", "BEFORE", 0)):     # the trained model, and the model as it started
    page = page_at(moment)
    with open(file, "w") as out:
        out.write("// Written by export.py from the real data. Do not edit by hand.\n")
        parts = [f" {json.dumps(name)}: {json.dumps(part)}" for name, part in page.items()]    # one part per line
        out.write(f"const {constant} = {{\n" + ",\n".join(parts) + "\n};\n")
    print(f"wrote {file} for:", ", ".join(name for name in page if name != "trained"))
