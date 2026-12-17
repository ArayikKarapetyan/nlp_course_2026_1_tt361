"""Tasks 1.2-1.3: GloVe training and saving.

If `glove_python_binary` (module `glove`) is installed it is used directly.
It only has wheels for Python <= 3.8, so on newer Python the same algorithm
runs from this file:
  1. co-occurrence matrix X inside a symmetric window of 5, each pair
     weighted by 1 / distance (as in the GloVe paper and glove_python),
  2. weighted least squares  J = sum f(X_ij) (w_i . c_j + b_i + b'_j - log X_ij)^2
     with f(x) = (x / x_max)^0.75 for x < x_max, otherwise 1,
  3. AdaGrad updates, one pass over all non-zero pairs per epoch
     (the inner loop is compiled with numba).
"""

from collections import defaultdict

import numpy as np

try:
    from numba import njit
except ImportError:  # works without numba, only much slower
    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]


def build_cooccurrence(sentences, word2id, window=5):
    counts = defaultdict(float)
    for sent in sentences:
        ids = [word2id[w] for w in sent if w in word2id]
        for i, wi in enumerate(ids):
            for d in range(1, window + 1):
                if i + d >= len(ids):
                    break
                wj = ids[i + d]
                counts[(wi, wj)] += 1.0 / d
                counts[(wj, wi)] += 1.0 / d
    rows = np.fromiter((k[0] for k in counts), dtype=np.int32, count=len(counts))
    cols = np.fromiter((k[1] for k in counts), dtype=np.int32, count=len(counts))
    vals = np.fromiter(counts.values(), dtype=np.float64, count=len(counts))
    return rows, cols, vals


@njit(cache=True)
def _epoch(W, C, bw, bc, gW, gC, gbw, gbc, rows, cols, vals, order, lr, x_max, alpha):
    loss = 0.0
    dim = W.shape[1]
    for t in range(order.shape[0]):
        k = order[t]
        i, j, x = rows[k], cols[k], vals[k]
        dot = 0.0
        for d in range(dim):
            dot += W[i, d] * C[j, d]
        diff = dot + bw[i] + bc[j] - np.log(x)
        weight = (x / x_max) ** alpha if x < x_max else 1.0
        fdiff = weight * diff
        loss += 0.5 * fdiff * diff
        for d in range(dim):
            gw = fdiff * C[j, d]
            gc = fdiff * W[i, d]
            W[i, d] -= lr * gw / np.sqrt(gW[i, d])
            C[j, d] -= lr * gc / np.sqrt(gC[j, d])
            gW[i, d] += gw * gw
            gC[j, d] += gc * gc
        bw[i] -= lr * fdiff / np.sqrt(gbw[i])
        bc[j] -= lr * fdiff / np.sqrt(gbc[j])
        gbw[i] += fdiff * fdiff
        gbc[j] += fdiff * fdiff
    return loss


class GloVe:
    def __init__(self, vector_size=100, window=5, learning_rate=0.05, epochs=10,
                 min_count=1, x_max=100.0, alpha=0.75, seed=42):
        self.vector_size, self.window, self.lr = vector_size, window, learning_rate
        self.epochs, self.min_count, self.x_max, self.alpha = epochs, min_count, x_max, alpha
        self.seed = seed
        self.losses = []

    def fit(self, sentences, verbose=True):
        freq = defaultdict(int)
        for s in sentences:
            for w in s:
                freq[w] += 1
        self.words = sorted(w for w, c in freq.items() if c >= self.min_count)
        self.word2id = {w: i for i, w in enumerate(self.words)}
        rows, cols, vals = build_cooccurrence(sentences, self.word2id, self.window)
        self.n_pairs = len(vals)
        if verbose:
            print(f"GloVe: vocabulary {len(self.words):,}, non-zero co-occurrences {self.n_pairs:,}")

        try:  # the library named in the assignment, when it can be installed
            from glove import Corpus, Glove
        except ImportError:
            Glove = None
        if Glove is not None:
            if verbose:
                print("  using glove_python_binary")
            corpus = Corpus(self.word2id)
            corpus.fit(sentences, window=self.window, ignore_missing=True)
            model = Glove(no_components=self.vector_size, learning_rate=self.lr,
                          alpha=self.alpha, max_count=self.x_max, random_state=self.seed)
            model.fit(corpus.matrix, epochs=self.epochs, no_threads=4, verbose=verbose)
            self.vectors = model.word_vectors.astype(np.float32)
            return self
        if verbose:
            print("  glove_python_binary not available -> own implementation (numba)")

        rng = np.random.default_rng(self.seed)
        V, D = len(self.words), self.vector_size
        W = (rng.random((V, D)) - 0.5) / D
        C = (rng.random((V, D)) - 0.5) / D
        bw, bc = np.zeros(V), np.zeros(V)
        gW, gC, gbw, gbc = np.ones((V, D)), np.ones((V, D)), np.ones(V), np.ones(V)
        for epoch in range(self.epochs):
            order = rng.permutation(self.n_pairs)
            loss = _epoch(W, C, bw, bc, gW, gC, gbw, gbc, rows, cols, vals, order,
                          self.lr, self.x_max, self.alpha)
            self.losses.append(loss / self.n_pairs)
            if verbose:
                print(f"  epoch {epoch + 1:2d}/{self.epochs}  mean loss {self.losses[-1]:.4f}")
        # Final vectors: word + context vectors (recommended in the GloVe paper).
        self.vectors = (W + C).astype(np.float32)
        return self

    def save(self, path):
        """Task 1.3: save in word2vec text format (loadable by gensim KeyedVectors)."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{len(self.words)} {self.vector_size}\n")
            for w, v in zip(self.words, self.vectors):
                f.write(w + " " + " ".join(f"{x:.6f}" for x in v) + "\n")

    def to_keyed_vectors(self):
        from gensim.models import KeyedVectors
        kv = KeyedVectors(self.vector_size)
        kv.add_vectors(self.words, self.vectors)
        return kv
