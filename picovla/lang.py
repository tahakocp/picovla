"""Instruction templates and a word tokenizer (no pretrained text model)."""
import os
import re

TRAIN = {
    "touch": ["touch the {c} block", "reach the {c} block", "tap {c}", "go to the {c} one"],
    "push": ["push the {c} block {d}", "move the {c} block {d}", "slide {c} {d}", "push {c} to the {d}"],
    "toward": ["push the {c} block to the {o} block", "move {c} next to {o}", "bring the {c} one to the {o} one"],
}
# Never seen in training. Used to measure how far the word model generalises.
HELDOUT = {
    "touch": ["poke the {c} block", "put your finger on {c}"],
    "push": ["shove the {c} block {d}", "{c} block goes {d}"],
    "toward": ["slide the {c} block over to {o}", "{c} to {o}"],
}
WORDS = sorted({w for k in TRAIN.values() for s in k for w in re.findall(r"[a-z]+", s.format(c="", d="", o=""))}
               | {"red", "green", "blue", "yellow", "left", "right", "up", "down"})
VOCAB = ["<pad>", "<unk>"] + WORDS
MAX_LEN = 10

# Never seen in training and made of words the word-table model has never met.
WILD = {
    "touch": ["press the {c} block", "nudge the {c} cube", "approach the {c} cube"],
    "push": ["drive the {c} cube {d}", "shove {c} {d} please", "get the {c} block going {d}"],
    "toward": ["bring {c} beside {o}", "move the {c} cube close to {o}", "shove {c} up against {o}"],
}


# Colour names the policy never sees in training; the wild split swaps them in.
SYNONYMS = {"red": ["crimson", "scarlet"], "green": ["emerald", "lime"],
            "blue": ["azure", "navy"], "yellow": ["gold", "amber"]}


# Aliases the GloVe model sees in place of the colour word in half of its training batches.
# Disjoint from SYNONYMS, so the wild split still tests words it has never been trained on.
ALIASES = {
    "red": ["maroon", "ruby", "burgundy", "cherry", "rose", "brick", "wine", "rust", "coral", "pink"],
    "green": ["mint", "olive", "jade", "forest", "teal", "moss", "sage", "pine", "grass", "kelly"],
    "blue": ["cyan", "sapphire", "cobalt", "indigo", "sky", "ocean", "turquoise", "denim", "ultramarine", "royal"],
    "yellow": ["lemon", "mustard", "banana", "canary", "saffron", "blonde", "sunny", "orange", "honey", "corn"],
}


def _extra_words():
    """Words that only the GloVe model can read: the rest of picovla/wvocab.txt after VOCAB."""
    path = os.path.join(os.path.dirname(__file__), "wvocab.txt")
    if not os.path.exists(path):
        return []
    return [w for w in open(path).read().split() if w not in VOCAB]


def phrase(task, rng, split="train"):
    pool = {"train": TRAIN, "heldout": HELDOUT, "wild": WILD}[split][task.kind]
    s = pool[rng.integers(len(pool))]
    c, o = task.color, task.arg
    if split == "wild":
        c = SYNONYMS[c][rng.integers(2)]
        o = SYNONYMS[o][rng.integers(2)] if o in SYNONYMS else o
    return s.format(c=c, d=task.arg, o=o)


# Ids 0..len(VOCAB)-1 are the same in both, so old demo data and checkpoints stay valid.
WVOCAB = VOCAB + _extra_words()
_INDEX = {w: i for i, w in enumerate(WVOCAB)}
_NARROW = {w: i for i, w in enumerate(VOCAB)}


def tokenize(text, wide=False):
    """wide=False reads only the original table (anything else is <unk>);
    wide=True uses WVOCAB, for the GloVe model."""
    idx = _INDEX if wide else _NARROW
    ids = [idx.get(w, 1) for w in re.findall(r"[a-z]+", text.lower())][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))
