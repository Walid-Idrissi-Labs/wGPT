"""Download a slice of TinyStories, clean it, turn it into token ids, and report what is in it.

Run it with:  uv run python prepare.py
"""

import json
import shutil
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

from wgpt.tokenizer import END, Tokenizer

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-"
DATA = Path("data")
DATA_MB = 200                                   # how much of the 2.2 GB training file to take
ALPHABET = {chr(code) for code in range(32, 127)} | {"\n"}     # plain keyboard characters
PLAIN = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "…": "..."})


def download(url, path, max_bytes=None):
    """Save url to path, or only its first max_bytes. Does nothing if the file is already there."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"Range": f"bytes=0-{max_bytes - 1}"} if max_bytes else {})
    part = path.with_suffix(".part")            # an interrupted download is never mistaken for a full one
    with urlopen(request) as response, open(part, "wb") as out:
        assert not max_bytes or response.status == 206, "the server ignored the size limit"
        shutil.copyfileobj(response, out, 2**20)    # 1 MB at a time, never the whole file in memory
    part.rename(path)


def stories(path, chunk_chars=2**20):
    """Yield each complete story of a raw file, reading the file one piece at a time.

    The text before the first marker and after the last may be cut off, so both are skipped.
    """
    tail, started = "", False
    with open(path, encoding="utf-8", errors="replace") as file:
        while chunk := file.read(chunk_chars):
            *whole, tail = (tail + chunk).split(END)    # the last piece may continue in the next chunk
            for story in whole:
                if started:
                    yield story
                started = True                  # the very first piece only switches this on


def clean(story):
    """Return the story with plain quotes and dashes, or None if it has to be dropped."""
    story = story.strip().translate(PLAIN)
    return story if story and set(story) <= ALPHABET else None


if __name__ == "__main__":
    report = {}                                 # what was counted, saved for the page
    for name, max_bytes in [("train", DATA_MB * 2**20), ("valid", None)]:
        raw = DATA / "raw" / f"{name}.txt"
        download(URL + name + ".txt", raw, max_bytes)
        kept, dropped, counts = 0, 0, Counter()
        with open(DATA / f"{name}.txt", "w") as out:
            for story in map(clean, stories(raw)):
                if story is None:
                    dropped += 1
                    continue
                kept += 1
                counts.update(story)            # count every character
                out.write(story + END + "\n")    # one marker closes each story
        print(f"{name}: kept {kept:,} stories, dropped {dropped:,}, {counts.total():,} characters")
        print(f"  alphabet ({len(counts)}): {''.join(sorted(counts))!r}")
        print(f"  rarest: {counts.most_common()[:-13:-1]}")
        report[name] = {"kept": kept, "dropped": dropped, "characters": counts.total(), "counts": dict(counts)}
    (DATA / "report.json").write_text(json.dumps(report))
    print("one story:\n" + next(stories(DATA / "valid.txt")).strip())

    tokenizer = Tokenizer(report["train"]["counts"])    # the vocabulary comes from the training text only
    tokenizer.save(DATA / "vocab.json")
    for name in report:
        with open(DATA / f"{name}.txt") as text, open(DATA / f"{name}.bin", "wb") as out:
            while lines := text.readlines(2**22):       # whole lines, about 4 MB at a time
                tokenizer.encode("".join(lines).replace(END + "\n", END)).tofile(out)
        print(f"{name}.bin: {(DATA / f'{name}.bin').stat().st_size // 2:,} tokens")
    print(f"vocabulary: {tokenizer.vocab_size} tokens")
