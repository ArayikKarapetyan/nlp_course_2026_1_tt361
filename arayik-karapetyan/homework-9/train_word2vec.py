"""Homework 9: Armenian Word2Vec on the ILUR news corpus.

Skip-gram with negative sampling (gensim), vector_size 300, window 5,
negative 15, epochs 20; words with frequency < 5 are removed.

    python train_word2vec.py --corpus path/to/ilur-news-corpus
    python train_word2vec.py --evaluate-only      # load models/ and run the tests

Output: models/word2vec_armenian.model (+ .npy files) and the evaluation below.
"""

import argparse
import logging
import os
import time
from pathlib import Path

from gensim.models import Word2Vec

from preprocessing import count_and_filter, split_sentences

MODEL_PATH = "models/word2vec_armenian.model"
PARAMS = dict(vector_size=300, window=5, negative=15, epochs=20,
              sg=1,          # skip-gram
              hs=0,          # negative sampling instead of hierarchical softmax
              min_count=5,   # frequency < 5 removed (already done, kept as a guard)
              sample=1e-4,   # down-sample very frequent words (է, և, ի ...)
              workers=os.cpu_count() or 4, seed=42)


def load_corpus(root, split):
    """Read every category folder of one split; returns sentences and file count."""
    sentences, n_files, per_category = [], 0, {}
    for category in sorted(p for p in (Path(root) / split).iterdir() if p.is_dir()):
        files = sorted(category.glob("*.txt"))
        per_category[category.name] = len(files)
        for f in files:
            sentences.extend(split_sentences(f.read_text(encoding="utf-8", errors="ignore")))
            n_files += 1
    return sentences, n_files, per_category


def train(corpus_root):
    t0 = time.time()
    sentences, n_files, per_category = load_corpus(corpus_root, "train")
    print(f"Training files: {n_files}  " + ", ".join(f"{c} {n}" for c, n in per_category.items()))
    n_tokens = sum(map(len, sentences))
    print(f"Sentences: {len(sentences):,}  tokens: {n_tokens:,}")

    sentences, freq, keep = count_and_filter(sentences, min_count=5)
    rare = len(freq) - len(keep)
    print(f"Vocabulary: {len(freq):,} words, {rare:,} rare words (< 5) removed -> {len(keep):,}")
    print(f"Tokens after removing rare words: {sum(map(len, sentences)):,}")
    print("Most frequent: " + ", ".join(f"{w} {c}" for w, c in freq.most_common(10)))

    print(f"\nTraining Word2Vec {PARAMS} ...")
    model = Word2Vec(sentences=sentences, **PARAMS)
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Saved {MODEL_PATH}  ({len(model.wv):,} words x {model.wv.vector_size} dims, "
          f"{time.time() - t0:.0f} s)")

    # Coverage of unseen text: how many test-split tokens have a vector.
    test_sents, n_test, _ = load_corpus(corpus_root, "test")
    test_tokens = [w for s in test_sents for w in s]
    covered = sum(w in model.wv for w in test_tokens)
    print(f"Test split: {n_test} files, {len(test_tokens):,} tokens, "
          f"{covered / len(test_tokens):.1%} have a vector")
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
SIMILAR = ["երևան", "կառավարություն", "ֆուտբոլ", "տնտեսություն", "թատրոն",
           "ձյուն", "վթար", "դրամ", "նախագահ", "երաժշտություն", "հիվանդանոց", "լավ"]

PAIRS = [("տղամարդ", "կին"), ("ֆուտբոլ", "մարզիկ"), ("ձյուն", "անձրև"), ("դոլար", "եվրո"),
         ("երևան", "գյումրի"), ("ֆուտբոլ", "անձրև"), ("թատրոն", "դոլար"), ("վթար", "ներկայացում")]

# a : b = c : ?   ->  vector(b) - vector(a) + vector(c)
ANALOGIES = [
    ("հայաստան", "երևան", "ռուսաստան", "մոսկվա"),
    ("հայաստան", "երևան", "ֆրանսիա", "փարիզ"),
    ("հայաստան", "հայկական", "ռուսաստան", "ռուսական"),
    ("տղամարդ", "կին", "տղա", "աղջիկ"),
    ("հայր", "մայր", "որդի", "դուստր"),
    ("դոլար", "ամն", "եվրո", "եվրոպա"),
    ("երևան", "երևանում", "գյումրի", "գյումրիում"),
    ("լավ", "վատ", "բարձր", "ցածր"),
]


def evaluate(model):
    wv = model.wv
    print("\n=== Most similar words (top 8) ===")
    for w in SIMILAR:
        if w not in wv:
            print(f"  {w}: not in vocabulary")
            continue
        print(f"  {w}: " + ", ".join(f"{s} {p:.2f}" for s, p in wv.most_similar(w, topn=8)))

    print("\n=== Cosine similarity of word pairs (related first, unrelated last) ===")
    for a, b in PAIRS:
        if a in wv and b in wv:
            print(f"  {a:12s} {b:12s} {wv.similarity(a, b):.3f}")

    print("\n=== Analogies  a : b = c : ?  (expected answer in brackets) ===")
    correct = total = 0
    for a, b, c, expected in ANALOGIES:
        if not all(w in wv for w in (a, b, c)):
            print(f"  {a} : {b} = {c} : ?   (word missing)")
            continue
        top = [w for w, _ in wv.most_similar(positive=[b, c], negative=[a], topn=5)]
        hit = expected in top
        correct += top[0] == expected
        total += 1
        print(f"  {a} : {b} = {c} : {top[0]:12s} [{expected}] {'top-5 hit' if hit else ''}"
              f"   top-5: {', '.join(top)}")
    print(f"  Top-1 accuracy: {correct}/{total}")

    print("\n=== Odd one out ===")
    for group in [["ֆուտբոլ", "բասկետբոլ", "շախմատ", "թատրոն"],
                  ["երևան", "գյումրի", "վանաձոր", "դոլար"],
                  ["ձյուն", "անձրև", "քամի", "կառավարություն"]]:
        if all(w in wv for w in group):
            print(f"  {group} -> {wv.doesnt_match(group)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="ilur-news-corpus")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.WARNING)
    model = Word2Vec.load(MODEL_PATH) if args.evaluate_only else train(args.corpus)
    evaluate(model)


if __name__ == "__main__":
    main()
