# Homework 10: GloVe vs Word2Vec vs FastText (Brown corpus)

| File | What it does |
|---|---|
| `dataset.py` | Task 1.1: all Brown sentences + my test sentences (Groups 1–6) |
| `glove_model.py` | Tasks 1.2–1.3: GloVe training (co-occurrence matrix, weighted least squares, AdaGrad) and saving |
| `compare_embeddings.py` | trains Word2Vec, FastText and GloVe on the same data, runs the 4 experiments, writes `results.md` |
| `glove_epochs_check.py` | extra: GloVe with 10 vs 50 epochs → `results_glove_50_epochs.md` |
| `output.txt`, `output_glove_epochs.txt` | console output of the runs |

```bash
pip install gensim nltk numba
python compare_embeddings.py     # ~11 min
python glove_epochs_check.py     # ~15 min
```

The models are saved to `models/` but not committed because of their size (FastText alone is ~800 MB):
- `glove_vectors.txt` (word2vec text format, loadable with `KeyedVectors.load_word2vec_format`),
- `word2vec.model`,
- `fasttext.model`.

## Part 1: Training

- **Data:** 56,780 sentences, 981,828 tokens, 40,236 words.
  - Groups 1–6 add the teach / compute / natural families and the rare words: unteachable 2×, recomputation 2×, unnaturalness 3×.
  - The OOV test words are never used. `unnaturally` already occurs once in the Brown corpus itself, so it is in every vocabulary.
- **Parameters, all models:** vector_size 100, window 5, epochs 10, min_count 1.
  - GloVe: learning_rate 0.05, x_max 100, α = 0.75.
  - Word2Vec and FastText: skip-gram, negative 5. FastText n-grams 3–6.
- **Library:** `glove_python_binary` only has wheels for Python ≤ 3.8, so it cannot be installed on Python 3.12. `glove_model.py` uses it when it is available. Otherwise it runs the same algorithm itself:
  - co-occurrence counts weighted by 1/distance: 2.85M non-zero pairs;
  - loss f(X)·(w·c + b + b̃ − log X)², f(x) = (x/100)^0.75;
  - AdaGrad; the loop is compiled with numba.
  - The loss falls from 0.026 to 0.0085 over the 10 epochs.

## Part 2: Results

The full tables are in [results.md](results.md).

### Experiment 1: OOV words

| Word | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teachable, unteacher, supercomputer, miscomputation | no vector | **vector** | no vector |
| unnaturally | in vocabulary | in vocabulary | in vocabulary |

FastText builds OOV vectors from character n-grams, and they make sense:
- teachable → unteachable;
- unteacher → teacher, unteach;
- miscomputation → recomputation, computation.

### Experiment 2: Rare words

| Pair | Word2Vec | FastText | GloVe |
|---|---|---|---|
| (unteachable, teacher) | 0.679 | 0.667 | −0.905 |
| (recomputation, computation) | 0.876 | **0.973** | 0.864 |
| (unnaturalness, natural) | 0.660 | **0.821** | −0.934 |

- FastText is best on 2 of 3 pairs, because the rare word shares most of its n-grams with the common word.
- GloVe fails on rare words. A word seen 2–3 times has only tiny co-occurrence counts, and f(x) gives them almost no weight in the loss.

### Experiment 3: Morphological relationships

| Model | teaching | computation |
|---|---|---|
| Word2Vec | counseling, qualifications, membership, scores, skills | iocs, glottochronological, glossary, sonnet, dharma |
| FastText | aching, preaching, approaching, bleaching, beaching | compilation, recomputation, complication, dilatation, compensation |
| GloVe | musical, ends, management, western, scientific (all 0.99) | maria, claude, predicting, glamor, sore (all 0.99) |

- **Word2Vec** gives meaning-based neighbours (education words for *teaching*). *computation* is too rare (10 times) to get good neighbours.
- **FastText** gives words that share spelling (*-aching*, *-tion*). This is morphology, but not always meaning.
- **GloVe** after 10 epochs gives near-random neighbours, all with similarity 0.99.

Average similarity inside a morphological family:

| Family | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teach family | 0.69 | **0.74** | −0.07 |
| compute family | 0.79 | **0.80** | 0.14 |

### Experiment 4: Morphological analogies

| Question | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teacher : teaching = computer : ? | manifold ✗ | **computing ✓** | postwar ✗ |
| natural : naturally = quick : ? | efficiently ✗ | **quickly ✓** | suddenly ✗ |

FastText solves both analogies, because the *-ing* and *-ly* n-grams carry the relation. Word2Vec and GloVe still give a word of the right kind (an *-ly* adverb), but not the correct one.

### Why GloVe is weak here (`results_glove_50_epochs.md`)

With 10 epochs, unrelated words are still very similar to each other (mean cosine of random pairs 0.56), so all neighbours score 0.99.

The same model trained for **50 epochs** is spread out more (mean cosine 0.38), and its neighbours become meaningful:
- `man` → woman, girl, boy, young;
- `money` → pay.

So the implementation works. GloVe needs much more data or more passes than 1M tokens × 10 epochs, while Word2Vec and FastText make many more updates per epoch, one for every (word, context) pair in the text.

## Conclusion

| | Word2Vec | FastText | GloVe |
|---|---|---|---|
| OOV words | ✗ | ✓ | ✗ |
| Rare words | medium | best | poor |
| Morphology / analogies | ✗ | ✓ | ✗ |
| Semantic neighbours of common words | best | spelling-based | needs more training |
| Learns from | local windows | local windows + character n-grams | global co-occurrence counts |

On a small corpus such as Brown, FastText is the best choice for OOV words, rare words and morphology, and Word2Vec gives the best meaning-based neighbours. GloVe shines on large corpora (billions of tokens), where its global statistics are reliable.
