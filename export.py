"""Write docs/data.js: the real numbers the page shows for every part that is built.

Run it with:  uv run python export.py   (after prepare.py)
"""

import inspect
import json
from pathlib import Path

import numpy as np

from prepare import DATA, stories
from wgpt.tokenizer import UNKNOWN, Tokenizer

REPO = "https://github.com/Walid-Idrissi-Labs/wGPT/blob/main/"
ROOT = Path(__file__).resolve().parent


def link(thing):
    """The GitHub address of a class or function, down to its first line."""
    file = Path(inspect.getsourcefile(thing)).resolve().relative_to(ROOT)
    return f"{REPO}{file}#L{inspect.getsourcelines(thing)[1]}"


def count(ids, token, step=2**24):
    """How often a token id appears, counted a slice at a time so the file is never loaded whole."""
    return sum(int((ids[i:i + step] == token).sum()) for i in range(0, len(ids), step))


# ---- text: what prepare.py counted ----
report = json.loads((DATA / "report.json").read_text())["train"]
alphabet = sorted(report["counts"].items(), key=lambda pair: -pair[1])     # most common first
assert sum(n for _, n in alphabet) == report["characters"]                 # the counts and the total agree
sample = next(story.strip() for story in stories(DATA / "valid.txt") if len(story) < 600)

# ---- tokenizer and token ids ----
tokenizer = Tokenizer.load(DATA / "vocab.json")
train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")           # read through a memory map
valid = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")
checks = ["Once upon a time", 'She said, "Hello!"\nThen she ran.', "x = 2", "café", "The end.<|endoftext|>Once"]

page = {
    "text": {
        "code": REPO + "prepare.py",
        "facts": [
            ["stories", f"{report['kept']:,}"],
            ["characters", f"{report['characters']:,}"],
            ["distinct characters", str(len(alphabet))],
            ["stories dropped while cleaning", str(report["dropped"])],
        ],
        "alphabet": alphabet,
        "sample": sample,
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
            ["tokens in the validation text", f"{len(valid):,}"],
            ["unknown tokens in validation", str(count(valid, tokenizer.tokens.index(UNKNOWN)))],
        ],
        "sample": [[tokenizer.tokens[i], int(i)] for i in train[:60]],
    },
}

with open("docs/data.js", "w") as out:
    out.write("// Written by export.py from the real data. Do not edit by hand.\n")
    out.write("const DATA = " + json.dumps(page, indent=1) + ";\n")
print("wrote docs/data.js for:", ", ".join(page))
