"""Turn text into token ids and back. For now one token is one character."""

import json

import numpy as np

END = "<|endoftext|>"       # the marker between two stories: one token, not thirteen characters
UNKNOWN = "<unk>"           # stands for any character the vocabulary does not have


class Tokenizer:
    def __init__(self, characters):
        assert all(ord(ch) < 127 for ch in characters), "characters must be plain ASCII"
        self.tokens = [END, UNKNOWN] + sorted(characters)       # id -> token
        self.vocab_size = len(self.tokens)
        self.table = np.ones(128, dtype=np.uint16)              # character code -> id, unknown (1) by default
        self.table[0] = 0                                       # code 0 stands in for the marker, see encode
        for i, ch in enumerate(self.tokens[2:], start=2):
            self.table[ord(ch)] = i

    def encode(self, text):
        """Text -> ids, shape (n,). The story marker becomes a single id."""
        # shortcut: a NUL character typed in the text would be read as a marker; our cleaned text has none
        codes = np.frombuffer(text.replace(END, "\0").encode("utf-32-le"), dtype=np.uint32)   # one code per character
        return self.table[np.minimum(codes, 127)]               # look them all up at once; past 127 is unknown

    def decode(self, ids):
        """Ids -> text."""
        return "".join(self.tokens[i] for i in ids)

    def save(self, path):
        path.write_text(json.dumps(self.tokens[2:]))            # the two special tokens are always there

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text()))
