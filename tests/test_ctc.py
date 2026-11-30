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

