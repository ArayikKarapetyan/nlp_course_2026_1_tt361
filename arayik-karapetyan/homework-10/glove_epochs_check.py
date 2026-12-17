"""Extra check: is GloVe with 10 epochs simply undertrained?

Trains the same GloVe model for 50 epochs and repeats the key tests.
Writes results_glove_50_epochs.md.

    python glove_epochs_check.py
"""

import numpy as np

from compare_embeddings import ANALOGIES, NEIGHBOUR_WORDS, RARE_PAIRS
from dataset import load_sentences
from glove_model import GloVe


def mean_random_cosine(kv, n=2000, seed=0):
    """Average cosine of random word pairs: near 1 means all vectors point the same way."""
    rng = np.random.default_rng(seed)
    v = kv.vectors / np.linalg.norm(kv.vectors, axis=1, keepdims=True)
    i, j = rng.integers(0, len(v), n), rng.integers(0, len(v), n)
    return float(np.mean(np.sum(v[i] * v[j], axis=1)))


def main():
    sentences = load_sentences()
    out = ["# GloVe: 10 vs 50 epochs\n"]
    for epochs in (10, 50):
        kv = GloVe(epochs=epochs).fit(sentences, verbose=False).to_keyed_vectors()
        out.append(f"## {epochs} epochs\n")
        out.append(f"- Mean cosine of random word pairs: {mean_random_cosine(kv):.3f}")
        for a, b in RARE_PAIRS:
            out.append(f"- similarity({a}, {b}) = {kv.similarity(a, b):.3f}")
        for w in NEIGHBOUR_WORDS + ["man", "church", "money"]:
            out.append(f"- {w}: " + ", ".join(f"{s} ({p:.2f})" for s, p in kv.most_similar(w, topn=5)))
        for a, b, c, exp in ANALOGIES:
            top = [w for w, _ in kv.most_similar(positive=[b, c], negative=[a], topn=5)]
            out.append(f"- {a} : {b} = {c} : **{top[0]}** (expected {exp}; top 5: {', '.join(top)})")
        out.append("")
        print("\n".join(out[-12:]))
    with open("results_glove_50_epochs.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
