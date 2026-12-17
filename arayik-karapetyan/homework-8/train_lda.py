"""Part 1: train an LDA model on the first 1000 documents of 20 Newsgroups.

    python train_lda.py
"""

import os

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from sklearn.datasets import fetch_20newsgroups

from preprocessing import DICT_PATH, MODEL_PATH, MODELS_DIR, preprocess

N_DOCS = 1000
NUM_TOPICS = 10
PASSES = 15


def main():
    # Dataset: training subset, headers / footers / quotes removed.
    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    docs = data.data[:N_DOCS]
    print(f"Documents: {len(docs)}")

    texts = [preprocess(d) for d in docs]
    print(f"Tokens after preprocessing: {sum(map(len, texts)):,}")

    # Dictionary, then drop very rare and very common words.
    dictionary = Dictionary(texts)
    before = len(dictionary)
    dictionary.filter_extremes(no_below=5, no_above=0.5)  # < 5 documents, > 50% of documents
    print(f"Vocabulary: {before:,} words -> {len(dictionary):,} after filtering")

    # Bag-of-Words representation.
    corpus = [dictionary.doc2bow(t) for t in texts]
    empty = sum(1 for c in corpus if not c)
    print(f"Empty documents after filtering (e.g. only quotes in the original): {empty}")

    lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=NUM_TOPICS, passes=PASSES,
                   alpha="auto", eta="auto", random_state=42)

    os.makedirs(MODELS_DIR, exist_ok=True)
    lda.save(MODEL_PATH)
    dictionary.save(DICT_PATH)
    print(f"Saved {MODEL_PATH} and {DICT_PATH}\n")

    print(f"Discovered topics (top 15 words):")
    for k in range(NUM_TOPICS):
        words = ", ".join(w for w, _ in lda.show_topic(k, topn=15))
        print(f"  Topic {k}: {words}")
    print("\nLearned alpha (topic prior): " + ", ".join(f"{a:.3f}" for a in lda.alpha))


if __name__ == "__main__":
    main()
