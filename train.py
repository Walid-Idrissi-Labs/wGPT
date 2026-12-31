"""Train the model: many small steps, each on fresh pieces of the training text.

Run it with:  uv run python train.py   (after prepare.py)
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from prepare import DATA
from wgpt.loss import CrossEntropyLoss
from wgpt.model import GPT, Config
from wgpt.optimizer import SGD, clip_grad_norm
from wgpt.tokenizer import Tokenizer

BATCH_SIZE = 64                             # pieces of text in one step
CONTEXT = 128                               # tokens in one piece
LEARNING_RATE = 1.25                        # the size of a step. Tried for 10,000 steps from three random starts each: 1, 1.1, 1.25 and 1.35 end within luck of each other, 1.25 lowest on average. Larger steps learn sooner and make a rougher run
N_HEAD = 4                                  # how many heads attention has. Tried for a whole run each: 2, 4 and 8 heads end within luck of each other and below 1 head, 4 lowest. More heads make every step slower
MAX_NORM = 1.0                              # the cap on a step: a blame longer than this, all tables together, is shortened to it. Without the cap this model was lost from one random start in three. GPT-3 was trained with the same cap
# after how many steps we look at the model and keep a copy of it: often at first, where it changes fastest. The last one ends the run: 50,000 steps, because this model keeps learning long after 10,000
MOMENTS = (0, 1, 2, 3, 6, 10, 18, 32, 56, 100, 178, 316, 562, 1_000, 1_778, 3_162, 5_623, 10_000, 17_783, 31_623, 50_000)
SEED = 0                                    # the same seed gives the same run
RUN = f"heads-{N_HEAD}"                     # the name of this run, with its number of heads. Its file stays when a later model is trained under another name
CHECKPOINTS = Path("checkpoints")           # where runs are kept
MAX_RUN_GB = 0.5                            # a run that would take more memory than this is not started


def get_batch(ids, batch_size, context, rng):
    """Random pieces of a long text: x (B, T), and y (B, T), the same pieces one token further on."""
    starts = rng.integers(0, len(ids) - context, batch_size)       # (B,) where each piece begins. Even the last possible one has a token after it
    pieces = ids[starts[:, None] + np.arange(context + 1)]         # (B, T + 1): only these tokens are read, never the whole file
    return pieces[:, :-1], pieces[:, 1:]


def evaluate(model, ids, tokens=200_000, run=CONTEXT):
    """The loss of the model on the first tokens of a text, a piece at a time: the model reads no more than its context at once, and this way it needs little memory.

    It runs the model, so call it between two steps, never between forward and backward.
    """
    loss = CrossEntropyLoss()
    return float(np.mean([loss.forward(model.forward(ids[None, i:i + run]), ids[None, i + 1:i + run + 1]) for i in range(0, tokens, run)]))


def memory_gauge():
    """How much memory the Mac still has easily to hand, in percent: 0 if it says it is short already, and 100 where there is no such gauge."""
    if sys.platform != "darwin":
        return 100                                                 # only macOS has it: elsewhere a run is not watched
    read = lambda name: int(subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout)
    return read("kern.memorystatus_level") if read("kern.memorystatus_vm_pressure_level") == 1 else 0      # level 1 is normal


def check_memory(config):
    """Stops the program before a run that would take too much memory, or when the Mac has too little to hand for it."""
    widest = max(config.vocab_size, 4 * config.d_model)            # how wide the widest array of a pass over a batch is: the scores, or the neurons of the MLP
    shares = config.n_head * CONTEXT                               # how wide the shares of attention are: every head keeps its own, a number for each token of the text
    numbers = BATCH_SIZE * CONTEXT * (16 * widest + 2 * shares)    # a pass holds about sixteen arrays as big as the widest, and measured, the shares take the room of two
    needs = 0.03 + 4 * numbers / 2**30                             # in GB: Python and numpy themselves, plus 4 bytes for each number. Measured: this run takes 0.15 GB
    gauge = memory_gauge()
    if needs > MAX_RUN_GB or gauge - 6 * needs < 50:               # every GB we take lowers the gauge by about 6, and we stay well clear of where macOS starts to swap
        raise SystemExit(f"not started: the run would take {needs:.2f} GB and the memory gauge reads {gauge}")


def fit(model, train, valid, rng):
    """Train the model on random pieces of the training text, up to the last of the MOMENTS.

    Returns what the model was at each moment: (steps taken, loss on the training text, loss on the unseen text, a copy of each table).
    """
    loss, optimizer = CrossEntropyLoss(), SGD(model.parameters(), LEARNING_RATE)
    print("  steps   loss on training text   on unseen text")
    kept, step = [], 0
    for moment in MOMENTS:
        while step < moment:                                               # train up to the moment
            x, y = get_batch(train, BATCH_SIZE, CONTEXT, rng)              # fresh text at every step
            loss.forward(model.forward(x), y)                              # how wrong the model is about it
            model.backward(loss.backward())                                # the blame on every number
            clip_grad_norm(model.parameters(), MAX_NORM)                   # a blame that is too long is shortened, so that one bad step cannot make the next one worse
            optimizer.step()                                               # every number moves a little
            step += 1
            if step % 250 == 0 and memory_gauge() < 46:                    # about every eight seconds: is the Mac getting short of memory?
                raise SystemExit(f"stopped after {step:,} steps: the Mac is getting short of memory. Nothing is kept, run it again later")
        on_train, on_valid = evaluate(model, train), evaluate(model, valid)
        kept.append((step, on_train, on_valid, *[getattr(layer, name).copy() for layer, name in model.parameters()]))     # copies of the tables, because the model moves on
        print(f"{step:>7,}   {on_train:>21.4f}   {on_valid:>14.4f}")
    return kept


if __name__ == "__main__":
    tokenizer = Tokenizer.load(DATA / "vocab.json")
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")       # read through a memory map, never loaded whole
    valid = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")       # text the model never trains on
    rng = np.random.default_rng(SEED)
    config = Config(vocab_size=tokenizer.vocab_size, context=CONTEXT, n_head=N_HEAD)
    model = GPT(config, rng)                                               # made first, so it starts from the same numbers as the page shows
    check_memory(config)
    kept = fit(model, train, valid, rng)

    steps, on_train, on_valid, *tables = map(np.array, zip(*kept))         # one array for each thing kept: the steps, the losses, and each table at every moment
    path = CHECKPOINTS / f"{RUN}.npz"
    CHECKPOINTS.mkdir(exist_ok=True)
    np.savez(path, steps=steps, train_loss=on_train, valid_loss=on_valid, **{f"table{n}": table for n, table in enumerate(tables)})
    print(f"\nKept {len(kept)} moments in {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print("It writes:", tokenizer.decode(model.generate(tokenizer.encode("Once upon"), 200, rng)))
