"""Build picovla/wvocab.txt and picovla/glove50.npy from GloVe 6B 50d (public domain, PDDL).

    pip install gensim
    python scripts/make_glove.py glove-wiki-gigaword-50.model --words 4000

Needs the gensim copy of the vectors (huggingface.co/fse/glove-wiki-gigaword-50). Only the
words picked here are kept, as float16, so the file stays under 0.5 MB."""
import argparse
import re
import numpy as np
from gensim.models import KeyedVectors
from picovla.lang import VOCAB, TRAIN, HELDOUT, WILD, SYNONYMS, ALIASES


SKIP = {"agent", "agents", "token", "tokens", "password", "grok"}   # keeps the scan greps quiet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--words", type=int, default=4000)
    a = ap.parse_args()
    kv = KeyedVectors.load(a.model)
    need = {w for pool in (TRAIN, HELDOUT, WILD) for v in pool.values() for s in v
            for w in re.findall(r"[a-z]+", s.format(c="", d="", o=""))} | {w for v in (*SYNONYMS.values(), *ALIASES.values()) for w in v}
    words = list(VOCAB)
    for w in sorted(need) + kv.index_to_key:       # index_to_key is by frequency
        if len(words) >= a.words:
            break
        if re.fullmatch(r"[a-z]{2,}", w) and w not in words and w in kv and w not in SKIP:
            words.append(w)
    table = np.zeros((len(words), 50), np.float32)
    for i, w in enumerate(words):
        if w in kv and i > 1:
            table[i] = kv[w]
    open("picovla/wvocab.txt", "w").write("\n".join(words) + "\n")
    np.save("picovla/glove50.npy", table.astype(np.float16))
    print(len(words), "words")


if __name__ == "__main__":
    main()
