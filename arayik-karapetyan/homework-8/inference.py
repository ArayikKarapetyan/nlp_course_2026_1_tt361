"""Part 3: classify new documents with the trained LDA model.

    python inference.py                 # topic summary + the 5 sample documents
    python inference.py "some text..."  # classify your own text
"""

import json
import os
import sys

from gensim.corpora import Dictionary
from gensim.models import LdaModel

from preprocessing import DICT_PATH, LABELS_PATH, MODEL_PATH, preprocess

SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K "
    "resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The "
    "research team published their findings in Nature journal. This discovery could provide "
    "insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players "
    "celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign "
    "the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite "
    "dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]


def load():
    lda = LdaModel.load(MODEL_PATH)
    dictionary = Dictionary.load(DICT_PATH)
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, encoding="utf-8") as f:
            labels = {int(k): v for k, v in json.load(f).items()}
    else:
        labels = {}
    labels = {k: labels.get(k, f"Topic {k}") for k in range(lda.num_topics)}
    return lda, dictionary, labels


def classify(text, lda, dictionary, top_n=3):
    """Preprocess like the training data -> BoW -> topic distribution -> top topics."""
    bow = dictionary.doc2bow(preprocess(text))
    known = sum(n for _, n in bow)
    dist = lda.get_document_topics(bow, minimum_probability=0.0)
    return sorted(dist, key=lambda x: -x[1])[:top_n], known


def show_result(text, lda, dictionary, labels):
    preview = text if len(text) <= 100 else text[:100] + "..."
    print(f"\nDocument: {preview}")
    topics, known = classify(text, lda, dictionary)
    print(f"  ({known} words found in the model's dictionary)")
    for k, p in topics:
        words = ", ".join(w for w, _ in lda.show_topic(k, topn=5))
        print(f"  {labels[k]:25s} {p:6.1%}   top words: {words}")


def main():
    lda, dictionary, labels = load()
    print(f"Loaded model with {lda.num_topics} topics:")
    for k in range(lda.num_topics):
        print(f"  {k}: {labels[k]:25s} ({', '.join(w for w, _ in lda.show_topic(k, topn=8))})")

    texts = sys.argv[1:] or SAMPLES
    for text in texts:
        show_result(text, lda, dictionary, labels)


if __name__ == "__main__":
    main()
