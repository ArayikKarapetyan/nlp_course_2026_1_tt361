"""Homework 5: Markov chain poetry generator.

Learns from robert_frost.txt (initial words, first-order and second-order
transitions) and generates 4 new lines.

    python poetry_generator.py                  # random (cumulative probability)
    python poetry_generator.py --deterministic  # always the most probable word
    python poetry_generator.py --seed 7         # reproducible random output
"""

import argparse
import random
import string
import sys
from collections import Counter, defaultdict

END = "END"
MAX_WORDS = 20  # safety limit: the deterministic method can loop forever


# ---------------------------------------------------------------------------
# 1. File reading and text processing
# ---------------------------------------------------------------------------
def read_lines(path):
    """Read the poem line by line; stop with a clear message on file errors."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.readlines()
    except FileNotFoundError:
        sys.exit(f"Error: file '{path}' was not found.")
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"Error: cannot read '{path}': {e}")


def tokenize(line):
    """Lowercase, remove punctuation, split into words."""
    table = str.maketrans("", "", string.punctuation + "’‘“”—")
    return line.lower().translate(table).split()


# ---------------------------------------------------------------------------
# 2. Training: the three dictionaries
# ---------------------------------------------------------------------------
def normalize(counter):
    """Counts -> probabilities: P(word) = count(word) / total_count."""
    total = sum(counter.values())
    return {w: c / total for w, c in counter.items()}


def train(lines):
    initial = Counter()                     # first word of a line
    first_order = defaultdict(Counter)      # w(t-1) -> w(t)
    second_order = defaultdict(Counter)     # (w(t-2), w(t-1)) -> w(t)
    n_lines = 0

    for line in lines:
        words = tokenize(line)
        if not words:
            continue
        n_lines += 1
        tokens = words + [END]
        initial[tokens[0]] += 1
        for i in range(1, len(tokens)):
            first_order[tokens[i - 1]][tokens[i]] += 1
            if i >= 2:
                second_order[(tokens[i - 2], tokens[i - 1])][tokens[i]] += 1

    # P(w1) = count(w1 as first word) / total number of lines
    initial_p = {w: c / n_lines for w, c in initial.items()}
    # P(wt | wt-1) = count(wt-1, wt) / count(wt-1)
    first_p = {w: normalize(nxt) for w, nxt in first_order.items()}
    # P(wt | wt-2, wt-1) = count(wt-2, wt-1, wt) / count(wt-2, wt-1)
    second_p = {ctx: normalize(nxt) for ctx, nxt in second_order.items()}
    return initial_p, first_p, second_p, n_lines


# ---------------------------------------------------------------------------
# 3. Word selection methods
# ---------------------------------------------------------------------------
def sample_cumulative(dist, rng):
    """Method A: cumulative probability on the number line [0, 1)."""
    r = rng.random()
    cumulative = 0.0
    for word, p in dist.items():
        cumulative += p
        if r < cumulative:
            return word
    return word  # guards against rounding (sum slightly below 1)


def pick_max(dist, rng=None):
    """Method B: deterministic, the word with the highest probability."""
    return max(dist, key=dist.get)


# ---------------------------------------------------------------------------
# 4. Generation
# ---------------------------------------------------------------------------
def generate_line(initial_p, first_p, second_p, choose, rng):
    w1 = choose(initial_p, rng)                 # P(w1)
    w2 = choose(first_p[w1], rng)               # P(w2 | w1)
    line = [w1]
    while w2 != END and len(line) < MAX_WORDS:
        line.append(w2)
        w1, w2 = w2, choose(second_p[(w1, w2)], rng)   # P(wt | wt-2, wt-1)
    return " ".join(line)


def show(title, dist, k=5):
    top = sorted(dist.items(), key=lambda x: -x[1])[:k]
    print(f"{title}: " + ", ".join(f"'{w}' {p:.3f}" for w, p in top))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="robert_frost.txt")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lines", type=int, default=4)
    args = parser.parse_args()

    initial_p, first_p, second_p, n_lines = train(read_lines(args.file))
    print(f"Trained on {n_lines} lines: {len(initial_p)} first words, "
          f"{len(first_p)} first-order states, {len(second_p)} second-order states\n")

    # A few learned probabilities (each distribution sums to 1).
    show("Initial P(w1)", initial_p)
    show("P(w | 'and')", first_p["and"])
    show("P(w | 'i')", first_p["i"])
    show("P(w | 'two', 'roads')", second_p[("two", "roads")])
    assert abs(sum(initial_p.values()) - 1) < 1e-9
    assert all(abs(sum(d.values()) - 1) < 1e-9 for d in first_p.values())

    rng = random.Random(args.seed)
    choose = pick_max if args.deterministic else sample_cumulative
    method = "B (deterministic)" if args.deterministic else "A (cumulative probability)"
    print(f"\nGenerated poem, method {method}:\n")
    for _ in range(args.lines):
        print("  " + generate_line(initial_p, first_p, second_p, choose, rng))


if __name__ == "__main__":
    main()
