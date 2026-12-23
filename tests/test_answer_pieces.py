"""5.11: an answer after a space is read with the space joined to its first piece, as in every text."""
import re

import torch

from evo.learning import skills


class Tok:
    def __init__(self):
        self.v = {}

    def encode(self, s):
        return [self.v.setdefault(p, len(self.v) + 1) for p in re.findall(r" ?[^ ]+| ", s)]

    def lang_id(self, lang):
        return 0


class Spy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        self.seen.extend(r.tolist() for r in x)
        return torch.zeros(x.shape[0], x.shape[1], 200)


def test_the_option_after_a_space_is_read_as_in_the_text():
    tok, m = Tok(), Spy()
    skills._option_logprobs(m, tok, [("Odpoveď: ", "sk"), ("Otázka?\n", "sk")], [["lopta"], ["lopta"]], "cpu")
    joint = [0] + tok.encode("Odpoveď: lopta")
    assert joint in [r[:len(joint)] for r in m.seen]
    first = [r for r in m.seen if r[:len(joint)] == joint][0]
    assert tok.v[" "] not in first[:len(joint)]                       # never the lone space before the answer
