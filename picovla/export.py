"""Write the weights as one float32 blob + a JSON index for web/model.js."""
import argparse
import json
import numpy as np
import torch
from .lang import VOCAB, WVOCAB, MAX_LEN
from .data import H


def read_web(base):
    meta = json.load(open(base + ".json"))
    flat = np.fromfile(base + ".bin", dtype="<f4")
    sd = {}
    for k, t in meta["tensors"].items():
        n = int(np.prod(t["shape"])) if t["shape"] else 1
        sd[k] = torch.from_numpy(flat[t["offset"]:t["offset"] + n].copy()).view(t["shape"])
    return sd


def load_web(model, base="web/model", flow=None):
    """Load the shipped web weights back into a PicoVLA (used by tests and evaluate).
    flow: base of a head-only export (web/flow); the L1 head is dropped then."""
    sd = read_web(base)
    if flow:
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")} | read_web(flow)
    model.load_state_dict(sd)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/picovla.pt")
    ap.add_argument("--out", default="web/model")
    ap.add_argument("--only", default="", help="key prefix, e.g. flow. to ship just the head")
    a = ap.parse_args()
    sd = {k: v for k, v in torch.load(a.ckpt).items() if k.startswith(a.only)}
    vocab = VOCAB
    if "word_map.weight" in sd:
        # word_map is linear, so applying it to every GloVe row now gives the browser an
        # ordinary (words x d) table and web/model.js needs no change
        from .model import PicoVLA
        m = PicoVLA(text="glove")
        with torch.no_grad():
            sd["word.weight"] = torch.nn.functional.linear(m.glove, sd.pop("word_map.weight"), sd.pop("word_map.bias"))
        vocab = WVOCAB
    index, blobs, off = {}, [], 0
    for k, v in sd.items():
        arr = v.float().numpy().astype("<f4").ravel()
        index[k] = {"shape": list(v.shape), "offset": off}
        blobs.append(arr)
        off += arr.size
    np.concatenate(blobs).tofile(a.out + ".bin")
    json.dump({"vocab": vocab, "max_len": MAX_LEN, "chunk": H, "tensors": index}, open(a.out + ".json", "w"))
    print(f"{off:,} floats -> {a.out}.bin ({off * 4 / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
