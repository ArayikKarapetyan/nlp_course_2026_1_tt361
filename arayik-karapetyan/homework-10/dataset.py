"""Task 1.1: training data shared by Word2Vec, FastText and GloVe.

All Brown corpus sentences plus the hand-written test sentences (Groups 1-6),
so that the morphological families and the rare words of the experiments
appear in the data. The OOV test words (teachable, unteacher, supercomputer,
miscomputation, unnaturally) are intentionally never used.
"""

import nltk

GROUPS = {
    "Group 1 - teach family": [
        "our teacher is teaching us to teach younger children",
        "my mother teaches music and my father teaches art",
        "the teacher said that teaching is a calling",
    ],
    "Group 2 - compute family": [
        "this computer can compute large numbers",
        "the result was computed by a computer program",
        "computational science depends on careful computation",
    ],
    "Group 3 - natural family": [
        "the river followed its natural course",
        "she smiled naturally and looked natural in the photo",
    ],
    "Group 4 - rare word unteachable": [
        "some people believe that wisdom is unteachable even by a good teacher",
        "the teacher refused to call any child unteachable",
    ],
    "Group 5 - rare word recomputation": [
        "the recomputation changed the final computation",
        "after recomputation the computation matched the report",
    ],
    "Group 6 - rare word unnaturalness": [
        "the unnaturalness of the dialogue made it seem less natural",
        "readers noticed the unnaturalness in a natural story",
    ],
}

OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]


def tokenize(words):
    """Lowercase and keep alphabetic tokens (the same rule for every model)."""
    return [w.lower() for w in words if w.isalpha()]


def load_sentences():
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    sentences = [tokenize(s) for s in brown.sents()]
    for group in GROUPS.values():
        sentences += [tokenize(s.split()) for s in group]
    return [s for s in sentences if s]


if __name__ == "__main__":
    sents = load_sentences()
    vocab = {w for s in sents for w in s}
    print(f"{len(sents):,} sentences, {sum(map(len, sents)):,} tokens, {len(vocab):,} words")
    print("OOV words present in training data:", [w for w in OOV_WORDS if w in vocab])
