import numpy as np

from hwbci.ctc import collapse, greedy_decode
from hwbci.text import BLANK, N_CLASSES, encode


def test_collapse_rule():
    a, b = encode("ab")
    assert collapse([a, a, BLANK, a, b, b, BLANK]) == [a, a, b]
    assert collapse([BLANK, BLANK]) == []


def test_greedy_decode_known_answer():
    ids = encode("hi")
    path = [BLANK, ids[0], ids[0], BLANK, ids[1], BLANK]
    lp = np.full((len(path), N_CLASSES), -10.0)
    lp[np.arange(len(path)), path] = -0.01
    assert greedy_decode(lp) == "hi"


def test_ctc_loss_known_answer():
    """Uniform posteriors over C classes, T=1, target of length 1: loss = log(C)."""
    import torch

    lp = torch.full((1, 1, N_CLASSES), -np.log(N_CLASSES))
    loss = torch.nn.CTCLoss(reduction="sum")(
        lp, torch.tensor([encode("a")]), torch.tensor([1]), torch.tensor([1])
    )
    assert float(loss) == np.float32(np.log(N_CLASSES))


def test_beam_search_matches_greedy_without_lm_on_peaked_input():
    from hwbci.ctc import beam_search

    ids = encode("hi")
    path = [BLANK, ids[0], ids[0], BLANK, ids[1], BLANK]
    lp = np.full((len(path), N_CLASSES), -10.0)
    lp[np.arange(len(path)), path] = -0.01
    assert beam_search(lp) == "hi"


def test_beam_search_repeated_letter_needs_blank():
    from hwbci.ctc import beam_search

    a = encode("a")[0]
    lp = np.full((3, N_CLASSES), -10.0)
    for t, c in enumerate([a, BLANK, a]):
        lp[t, c] = -0.01
    assert beam_search(lp) == "aa"
    lp2 = np.full((2, N_CLASSES), -10.0)
    lp2[:, a] = -0.01
    assert beam_search(lp2) == "a"


def test_beam_search_beats_greedy_when_paths_sum():
    """Classic CTC example: the best single path is blank, but 'a' wins once alignments are summed."""
    from hwbci.ctc import beam_search

    a = encode("a")[0]
    lp = np.full((2, N_CLASSES), -20.0)
    lp[:, BLANK] = np.log(0.6)
    lp[:, a] = np.log(0.4)
    assert greedy_decode(lp) == ""  # best path: blank, blank = 0.36
    # P('a') = 0.4*0.4 + 0.4*0.6 + 0.6*0.4 = 0.64 > P('') = 0.36
    assert beam_search(lp) == "a"


def test_lm_pulls_ambiguous_character_towards_likely_text():
    from hwbci.ctc import beam_search
    from hwbci.lm import CharNGram
    from hwbci.text import encode as enc

    lm = CharNGram(order=3).fit(["the>cat>sat~"] * 50)
    # position 3: 'a' vs 'u' equally likely acoustically; the LM must prefer "cat"
    seq = enc("cat")
    lp = np.full((3, N_CLASSES), -20.0)
    for t, i in enumerate(seq):
        lp[t, i] = np.log(0.9)
    lp[1, enc("u")[0]] = np.log(0.9)
    lp[1, enc("a")[0]] = np.log(0.9)
    assert "cut" in beam_search(lp, lm=None) or "cat" in beam_search(lp, lm=None)
    assert beam_search(lp, lm=lm, lm_weight=2.0) == "cat"
