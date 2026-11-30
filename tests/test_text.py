import pytest

from hwbci.text import decode, edit_distance, encode, error_rates, normalize_for_scoring


def test_encode_decode_roundtrip():
    s = "hello>world,it's~"
    assert decode(encode(s)) == s


def test_encode_unknown_char_raises():
    with pytest.raises(ValueError):
        encode("A")


def test_edit_distance_hand_computed():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance(["a", "b"], ["a", "c", "b"]) == 1


def test_error_rates_hand_computed():
    # ref "the>cat" (6 letters+space = 7 chars), hyp "the>cut": 1 char error, 1 of 2 words wrong
    r = error_rates(["the>cat"], ["the>cut"])
    assert r["cer"] == pytest.approx(100 / 7)
    assert r["wer"] == pytest.approx(50.0)


def test_error_rates_are_corpus_level():
    # 1 error / 4 chars and 0 / 8 chars -> 1/12, not mean(25%, 0%)
    r = error_rates(["abcd", "abcdefgh"], ["abxd", "abcdefgh"])
    assert r["cer"] == pytest.approx(100 / 12)


def test_periods_ignored_in_scoring():
    assert normalize_for_scoring("a>b~") == "a b"
    assert error_rates(["a>b~"], ["a>b"])["cer"] == 0.0


def test_bootstrap_ci_brackets_point_estimate_and_is_degenerate_for_perfect():
    from hwbci.text import bootstrap_ci

    refs = ["abcd", "efgh", "ijkl", "mnop"]
    hyps = ["abcd", "efgx", "ijkl", "mnop"]
    lo, hi = bootstrap_ci(refs, hyps, n=500)
    assert lo <= error_rates(refs, hyps)["cer"] <= hi
    assert bootstrap_ci(refs, refs, n=100) == (0.0, 0.0)
