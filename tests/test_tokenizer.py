import numpy as np

from wgpt.tokenizer import END, UNKNOWN, Tokenizer


def test_tokens_start_with_markers_then_sorted_characters():
    """Id 0 is END, id 1 is UNKNOWN, then the characters in sorted order, whatever the input type."""
    expected = [END, UNKNOWN, "\n", " ", ".", "a", "b", "c"]
    assert Tokenizer("abc .\n").tokens == expected
    assert Tokenizer(set("abc .\n")).tokens == expected
    assert Tokenizer(list("cba .\n")).tokens == expected
    assert Tokenizer({c: 0 for c in "abc .\n"}).tokens == expected
    assert Tokenizer("abc .\n").vocab_size == len(expected)


def test_encode_gives_one_id_per_character():
    """Each character maps to its id, returned as a uint16 array of shape (n,)."""
    ids = Tokenizer("abc .\n").encode("cab. ")
    assert isinstance(ids, np.ndarray)
    assert ids.dtype == np.uint16
    assert ids.shape == (5,)
    assert list(ids) == [7, 5, 6, 4, 3]


def test_encode_end_marker_becomes_single_zero():
    """Every END marker in the text becomes id 0, however many there are."""
    assert list(Tokenizer("abc .\n").encode("a" + END + "b" + END)) == [5, 0, 6, 0]


def test_encode_unknown_characters_become_one_each():
    """Characters outside the vocabulary, including non-ASCII, each become id 1."""
    assert list(Tokenizer("abc .\n").encode("Aéa“b")) == [1, 1, 5, 1, 6]


def test_encode_empty_string_gives_empty_array():
    """An empty string gives an empty uint16 array of shape (0,)."""
    ids = Tokenizer("ab").encode("")
    assert ids.shape == (0,)
    assert ids.dtype == np.uint16


def test_decode_maps_ids_back_to_text():
    """Ids decode to their characters, id 0 to the END text and id 1 to the UNKNOWN text."""
    tok = Tokenizer("abc .\n")
    assert tok.decode([7, 5, 6, 4, 3]) == "cab. "
    assert tok.decode(np.array([5, 0, 6])) == "a" + END + "b"
    assert tok.decode([1]) == UNKNOWN


def test_round_trip_keeps_text_with_vocabulary_and_markers():
    """Text made only of vocabulary characters and END markers decodes to itself."""
    tok = Tokenizer("abc .\n")
    text = "a b\nc." + END + "cab" + END
    assert tok.decode(tok.encode(text)) == text


def test_save_then_load_keeps_tokens(tmp_path):
    """A saved tokenizer loads back with the same tokens."""
    path = tmp_path / "vocab.txt"
    tok = Tokenizer("abc .\n")
    tok.save(path)
    assert Tokenizer.load(path).tokens == tok.tokens
