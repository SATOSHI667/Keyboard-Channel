"""N-gram beam-search decoder for keystroke recognition.
OWNER: Member 2

Turns the CNN's noisy per-click probabilities into the most likely TEXT by
combining the acoustic score with an English character n-gram language model.
This is the technique keytap2/keytap3 and other acoustic attacks rely on, and
it is what makes the output readable instead of a scramble of likely keys.

Use:
    from language_decoder import NgramDecoder
    dec = NgramDecoder(classes)              # classes = list like ['a','b',...,'space']
    text = dec.decode(prob_seq)              # prob_seq = list of softmax vectors (one per click)

Compared to greedy argmax, beam search can fix a wrong top-1 guess when the
language model makes a neighbouring key far more plausible in context
(e.g. acoustic says "th[qe]" but English makes "the" win).
"""

import re
import math
from collections import defaultdict

# A compact English corpus to estimate character bigram/trigram stats.
# More text here = better language model. Add a book/corpus for production.
_CORPUS = """
the quick brown fox jumps over the lazy dog. she sells sea shells by the sea
shore. people often type passwords quotes queries and short sentences while
others are listening nearby. a proper water pizza quote is a strange sweet
typewriter string but it tests the rarer letters. research shows that acoustic
side channels can recover text from the sound of keys. we train a model on real
keystrokes and then decode new recordings into words. common words like that
this with have from they will your what when make like time just know take into
your people could other than then them these some would about which their said
each because keyboard audio attack defense shield noise microphone phone spectro
gram neural network accuracy validation session recording letter character word
"""


def _clean(txt):
    return re.sub(r"[^a-z ]+", " ", txt.lower())


class NgramDecoder:
    def __init__(self, classes, corpus: str = _CORPUS, lm_weight: float = 0.7,
                 beam_width: int = 12, order: int = 2):
        """
        classes    : list of class labels in the model's output order (e.g. 'a'..'z','space')
        lm_weight  : how much the language model counts vs the acoustics (0 = ignore LM)
        beam_width : how many candidate sequences to keep
        order      : 2 = bigram (prev char), 3 = trigram (prev two chars)
        """
        self.classes = list(classes)
        self.lm_weight = lm_weight
        self.beam_width = beam_width
        self.order = order
        self.idx_to_char = {i: self._to_char(c) for i, c in enumerate(self.classes)}
        self._build_lm(_clean(corpus))

    def _to_char(self, label):
        # map class labels to a single decode character
        if label == "space":
            return " "
        if len(label) == 1:
            return label
        return ""  # symbols/other: no language scoring, emitted as-is via label

    def _build_lm(self, text):
        ctx = defaultdict(lambda: defaultdict(int))
        n = self.order
        pad = " " * (n - 1)
        text = pad + text
        for i in range(n - 1, len(text)):
            prev = text[i - (n - 1):i]
            ch = text[i]
            ctx[prev][ch] += 1
        # to log-probabilities with add-1 smoothing over the letter+space alphabet
        self.alphabet = "abcdefghijklmnopqrstuvwxyz "
        self.logp = {}
        V = len(self.alphabet)
        self.ctx_counts = ctx
        self.V = V

    def _lm_logprob(self, prev, ch):
        if ch not in self.alphabet:
            return math.log(1.0 / self.V)      # neutral for non-letters
        counts = self.ctx_counts.get(prev)
        total = sum(counts.values()) if counts else 0
        c = counts.get(ch, 0) if counts else 0
        return math.log((c + 1) / (total + self.V))   # add-1 smoothing

    def decode(self, prob_seq):
        """prob_seq: list of 1-D arrays, each a softmax over `classes` for one click.
        Returns the decoded string."""
        n = self.order
        # beam entries: (total_score, decoded_string, context)
        beams = [(0.0, "", " " * (n - 1))]
        for probs in prob_seq:
            # take the top acoustic candidates for speed
            top = sorted(range(len(probs)), key=lambda i: -probs[i])[:8]
            new = []
            for score, text, ctx in beams:
                for i in top:
                    ac = probs[i]
                    if ac <= 0:
                        continue
                    label = self.classes[i]
                    ch = self.idx_to_char.get(i, "")
                    ac_lp = math.log(ac)
                    lm_lp = self._lm_logprob(ctx, ch) if ch else math.log(1.0 / self.V)
                    s = score + ac_lp + self.lm_weight * lm_lp
                    out = text + (ch if ch else f"[{label}]")
                    newctx = (ctx + (ch if ch else " "))[-(n - 1):]
                    new.append((s, out, newctx))
            new.sort(key=lambda x: -x[0])
            beams = new[:self.beam_width]
        return beams[0][1] if beams else ""

    def decode_greedy(self, prob_seq):
        """Plain argmax, for comparison."""
        out = []
        for probs in prob_seq:
            i = int(max(range(len(probs)), key=lambda j: probs[j]))
            ch = self.idx_to_char.get(i, "")
            out.append(ch if ch else f"[{self.classes[i]}]")
        return "".join(out)


if __name__ == "__main__":
    # tiny self-test with synthetic probabilities
    import numpy as np
    classes = list("abcdefghijklmnopqrstuvwxyz") + ["space"]
    dec = NgramDecoder(classes)
    # fake a slightly-wrong sequence for "the dog": make 'h' and 'n' ambiguous
    def one(ch, conf=0.6):
        v = np.full(len(classes), (1 - conf) / (len(classes) - 1))
        v[classes.index(ch)] = conf
        return v
    seq = [one("t"), one("n", 0.45), one("e"), one("space"), one("d"), one("o"), one("g")]
    # make click 2 ambiguous between h and n
    seq[1][classes.index("h")] = 0.40
    print("greedy:", dec.decode_greedy(seq))
    print("beam  :", dec.decode(seq))
