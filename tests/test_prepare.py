import pytest

from prepare import SEPARATOR, clean, stories

CHUNKS = [1, 2, 5, 13, 64, 2**20]


def test_clean_strips_and_replaces_punctuation():
    """Whitespace is stripped, newlines are kept, and typographic marks become ASCII."""
    assert clean("  “hi” ‘there’ – a — b…  ") == "\"hi\" 'there' - a - b..."
    assert clean("one\ntwo") == "one\ntwo"


def test_clean_returns_none_for_empty_or_non_ascii():
    """Empty, whitespace-only, non-ASCII, tab and \\x92 stories give None."""
    for bad in ["", "   \n ", "café", "a\tb", "a\x92b"]:
        assert clean(bad) is None


@pytest.mark.parametrize("chunk", CHUNKS)
def test_stories_yields_inner_pieces_untouched(tmp_path, chunk):
    """Only the pieces between two markers are yielded, in order and not stripped."""
    path = tmp_path / "raw.txt"
    path.write_text("aaa" + SEPARATOR + " bbb \n" + SEPARATOR + "ccc" + SEPARATOR + "ddd", encoding="utf-8")
    assert list(stories(path, chunk)) == [" bbb \n", "ccc"]


@pytest.mark.parametrize("chunk", CHUNKS)
def test_stories_keeps_non_ascii_unchanged(tmp_path, chunk):
    """Non-ASCII characters inside a story come out exactly as written."""
    path = tmp_path / "raw.txt"
    path.write_text("x" + SEPARATOR + "café “q”" + SEPARATOR + "y", encoding="utf-8")
    assert list(stories(path, chunk)) == ["café “q”"]


@pytest.mark.parametrize("chunk", CHUNKS)
def test_stories_with_fewer_than_two_markers_yields_nothing(tmp_path, chunk):
    """A file with no marker or a single marker yields no stories."""
    path = tmp_path / "raw.txt"
    path.write_text("no marker here", encoding="utf-8")
    assert list(stories(path, chunk)) == []
    path.write_text("a" + SEPARATOR + "b", encoding="utf-8")
    assert list(stories(path, chunk)) == []
