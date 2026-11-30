import numpy as np
import pytest

from hwbci.lm import CharNGram, clean_text
from hwbci.text import encode


def test_clean_text_maps_to_dataset_alphabet():
    assert clean_text("Hello, World. It's 42 now!") == ["hello,>world~", "it's>now?"]


def test_distribution_sums_to_one():
    lm = CharNGram(order=4).fit(["abc>abd>abc~"] * 5)
    for hist in [(), (1,), (1, 2), (9, 9, 9)]:
        assert lm.dist(hist).sum() == pytest.approx(1.0)


def test_deterministic_text_gets_high_probability():
    lm = CharNGram(order=4).fit(["abababab"] * 20)
    a, b = encode("ab")
    assert lm.dist((a,))[b] > 0.8
    assert lm.log_prob("abab") > lm.log_prob("abba")


def test_save_load_roundtrip(tmp_path):
    lm = CharNGram(order=3).fit(["the>cat~", "the>dog~"])
    lm.save(tmp_path / "lm.npz")
    lm2 = CharNGram.load(tmp_path / "lm.npz")
    np.testing.assert_allclose(lm.dist((5, 6)), lm2.dist((5, 6)))
