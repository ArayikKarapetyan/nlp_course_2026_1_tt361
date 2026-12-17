"""Homework 10: GloVe vs Word2Vec vs FastText on the Brown corpus.

Trains the three models on the same data with the same parameters
(vector_size 100, window 5, epochs 10, min_count 1) and runs the four
experiments of the assignment. Results are printed and written to results.md.

    python compare_embeddings.py
"""

import os
import time

import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec

from dataset import OOV_WORDS, load_sentences
from glove_model import GloVe

COMMON = dict(vector_size=100, window=5, epochs=10, min_count=1, seed=42, workers=1)
RARE_PAIRS = [("unteachable", "teacher"), ("recomputation", "computation"),
              ("unnaturalness", "natural")]
NEIGHBOUR_WORDS = ["teaching", "computation"]
ANALOGIES = [("teacher", "teaching", "computer", "computing"),
             ("natural", "naturally", "quick", "quickly")]
FAMILIES = {"Family 1": ["teach", "teacher", "teaching", "teaches"],
            "Family 2": ["compute", "computer", "computation", "computed", "computational"]}


def train_all(sentences):
    os.makedirs("models", exist_ok=True)
    t = time.time()
    w2v = Word2Vec(sentences, sg=1, negative=5, **COMMON)
    w2v.save("models/word2vec.model")
    print(f"Word2Vec trained ({time.time() - t:.0f} s)")
    t = time.time()
    ft = FastText(sentences, sg=1, negative=5, min_n=3, max_n=6, **COMMON)
    ft.save("models/fasttext.model")
    print(f"FastText trained ({time.time() - t:.0f} s)")
    t = time.time()
    glove = GloVe(vector_size=100, window=5, learning_rate=0.05, epochs=10, min_count=1)
    glove.fit(sentences)
    glove.save("models/glove_vectors.txt")                       # Task 1.3
    glove_kv = KeyedVectors.load_word2vec_format("models/glove_vectors.txt")  # reload check
    print(f"GloVe trained and saved to models/glove_vectors.txt ({time.time() - t:.0f} s)")
    return {"Word2Vec": w2v.wv, "FastText": ft.wv, "GloVe": glove_kv}


def has_vector(kv, word):
    """FastText always builds a vector from n-grams; the others only for known words."""
    try:
        kv[word]
        return True
    except KeyError:
        return False


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def run(models, out):
    names = list(models)

    def table(header, rows):
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "---|" * len(header))
        out.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
        out.append("")

    out.append("## Experiment 1: OOV words\n")
    rows = []
    for w in OOV_WORDS:
        row = [w]
        for n in names:
            known = w in models[n].key_to_index
            ok = has_vector(models[n], w)
            row.append("vector (from n-grams)" if ok and not known else
                       "vector (in vocab)" if ok else "**no vector** (KeyError)")
        rows.append(row)
    table(["Word"] + names, rows)
    ft = models["FastText"]
    rows = []
    for w in OOV_WORDS:
        sims = ft.most_similar(w, topn=3)
        rows.append([w, ", ".join(f"{s} ({p:.2f})" for s, p in sims)])
    out.append("FastText neighbours of the OOV words (vectors built from character n-grams):\n")
    table(["OOV word", "FastText top 3"], rows)

    out.append("## Experiment 2: rare words (cosine similarity)\n")
    rows = []
    for a, b in RARE_PAIRS:
        row = [f"({a}, {b})"]
        for n in names:
            kv = models[n]
            row.append(fmt(kv.similarity(a, b)) if has_vector(kv, a) and has_vector(kv, b) else "n/a")
        rows.append(row)
    table(["Pair"] + names, rows)

    out.append("## Experiment 3: morphological relationships\n")
    for w in NEIGHBOUR_WORDS:
        out.append(f"Top 5 most similar to **{w}**:\n")
        table(["Model", "Top 5"],
              [[n, ", ".join(f"{s} ({p:.2f})" for s, p in models[n].most_similar(w, topn=5))]
               for n in names])
    out.append("Average cosine similarity inside each morphological family "
               "(all pairs of family members):\n")
    rows = []
    for fam, words in FAMILIES.items():
        row = [f"{fam}: {', '.join(words)}"]
        for n in names:
            kv = models[n]
            sims = [kv.similarity(a, b) for i, a in enumerate(words) for b in words[i + 1:]]
            row.append(fmt(float(np.mean(sims))))
        rows.append(row)
    table(["Family"] + names, rows)

    out.append("## Experiment 4: morphological analogies\n")
    rows = []
    for a, b, c, expected in ANALOGIES:
        row = [f"{a} : {b} = {c} : ? (expected *{expected}*)"]
        for n in names:
            top = models[n].most_similar(positive=[b, c], negative=[a], topn=5)
            words = [w for w, _ in top]
            mark = "✓" if words[0] == expected else ("top-5" if expected in words else "✗")
            row.append(f"**{words[0]}** {mark}<br>top 5: {', '.join(words)}")
        rows.append(row)
    table(["Analogy"] + names, rows)

    # Sanity check of semantic quality on common words.
    out.append("## Extra: common words (semantic quality check)\n")
    rows = []
    for w in ["man", "money", "church", "car"]:
        rows.append([w] + [", ".join(s for s, _ in models[n].most_similar(w, topn=5)) for n in names])
    table(["Word"] + names, rows)


def main():
    sentences = load_sentences()
    vocab = {w for s in sentences for w in s}
    print(f"Data: {len(sentences):,} sentences, {sum(map(len, sentences)):,} tokens, "
          f"{len(vocab):,} distinct words")
    freq = {}
    for s in sentences:
        for w in s:
            freq[w] = freq.get(w, 0) + 1
    rare_info = ", ".join(f"{w} {freq.get(w, 0)}" for p in RARE_PAIRS for w in p)
    print(f"Frequencies: {rare_info}")
    models = train_all(sentences)

    out = ["# Results: Word2Vec vs FastText vs GloVe (Brown corpus)\n",
           f"Data: {len(sentences):,} sentences, {sum(map(len, sentences)):,} tokens, "
           f"{len(vocab):,} words. Parameters for all models: vector_size 100, window 5, "
           "epochs 10, min_count 1 (GloVe: learning_rate 0.05, x_max 100, alpha 0.75; "
           "Word2Vec/FastText: skip-gram, negative 5, FastText n-grams 3-6).\n",
           f"Word frequencies in the training data: {rare_info}.\n"]
    run(models, out)
    text = "\n".join(out)
    with open("results.md", "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
