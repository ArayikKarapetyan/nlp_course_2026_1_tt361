"""Homework 7: Hidden Markov Model - student mood analysis.

Hidden state: mood (H = Happy, S = Sad). Observation: shirt colour (R, G, B).
Part 1 learns the initial, transition and emission matrices by counting.
Part 2 scores all 8 mood sequences for the colours R, B, G and picks the most
likely one; the answer is checked with the Viterbi algorithm.

    python hmm_student_mood.py
"""

from collections import Counter
from fractions import Fraction
from itertools import product

import pandas as pd

STATES = ["H", "S"]
COLORS = ["R", "G", "B"]
OBSERVED = ["R", "B", "G"]


def fmt(fr):
    return f"{float(fr):.4f} ({fr.numerator}/{fr.denominator})"


# ---------------------------------------------------------------------------
# Part 1: parameter learning
# ---------------------------------------------------------------------------
def learn(df):
    df = df.sort_values(["StudentID", "Day"])
    first_day = df.groupby("StudentID").first()

    # P(M1) = Count(M1 on first day) / total students
    start_counts = Counter(first_day["Mood"])
    n_students = len(first_day)
    pi = {s: Fraction(start_counts[s], n_students) for s in STATES}

    # P(M2 | M1) = Count(M1 -> M2) / Count(M1)
    # Transitions are counted inside each student's own sequence of days;
    # Count(M1) is the number of times M1 is followed by another day.
    trans = Counter()
    for _, g in df.groupby("StudentID"):
        moods = g["Mood"].tolist()
        trans.update(zip(moods, moods[1:]))
    from_counts = Counter()
    for (a, _), n in trans.items():
        from_counts[a] += n
    A = {a: {b: Fraction(trans[(a, b)], from_counts[a]) for b in STATES} for a in STATES}

    # P(C | M) = Count(C, M) / Count(M)
    emis = Counter(zip(df["Mood"], df["ShirtColor"]))
    mood_counts = Counter(df["Mood"])
    B = {s: {c: Fraction(emis[(s, c)], mood_counts[s]) for c in COLORS} for s in STATES}
    return pi, A, B, trans, emis, mood_counts, start_counts


# ---------------------------------------------------------------------------
# Part 2: scoring every mood sequence
# ---------------------------------------------------------------------------
def joint_probability(moods, colors, pi, A, B):
    """P(M1,M2,M3,C1,C2,C3) = P(M1) P(C1|M1) P(M2|M1) P(C2|M2) P(M3|M2) P(C3|M3)."""
    p = pi[moods[0]] * B[moods[0]][colors[0]]
    for t in range(1, len(moods)):
        p *= A[moods[t - 1]][moods[t]] * B[moods[t]][colors[t]]
    return p


def viterbi(colors, pi, A, B):
    """Keep only the best path into each state at every step."""
    V = [{s: pi[s] * B[s][colors[0]] for s in STATES}]
    back = [{}]
    for t in range(1, len(colors)):
        V.append({})
        back.append({})
        for s in STATES:
            prev = max(STATES, key=lambda p: V[t - 1][p] * A[p][s])
            V[t][s] = V[t - 1][prev] * A[prev][s] * B[s][colors[t]]
            back[t][s] = prev
    last = max(STATES, key=lambda s: V[-1][s])
    path = [last]
    for t in range(len(colors) - 1, 0, -1):
        path.insert(0, back[t][path[0]])
    return path, V[-1][last]


def main():
    df = pd.read_csv("student_data.csv")
    print(f"Data: {df['StudentID'].nunique()} students x {df['Day'].nunique()} days = {len(df)} rows\n")
    pi, A, B, trans, emis, mood_counts, start_counts = learn(df)

    print("PART 1: PARAMETER LEARNING\n")
    print("Initial probability distribution P(M1)")
    for s in STATES:
        print(f"  P(M1={s}) = {start_counts[s]}/{sum(start_counts.values())} = {fmt(pi[s])}")

    print("\nTransition matrix P(M2 | M1)  (counts of M1 -> M2 inside each student)")
    print("          to H                 to S")
    for a in STATES:
        print(f"  from {a}  " + "  ".join(
            f"{float(A[a][b]):.4f} ({trans[(a, b)]}/{sum(trans[(a, x)] for x in STATES)})".ljust(20)
            for b in STATES))
    print("  counts: " + ", ".join(f"{a}->{b}: {trans[(a, b)]}" for a in STATES for b in STATES))

    print("\nEmission matrix P(C | M)")
    print("          " + "".join(f"{c:21s}" for c in COLORS))
    for s in STATES:
        print(f"  {s} (n={mood_counts[s]:2d}) " + "".join(
            f"{float(B[s][c]):.4f} ({emis[(s, c)]}/{mood_counts[s]})".ljust(21) for c in COLORS))

    for s in STATES:
        assert sum(A[s].values()) == 1 and sum(B[s].values()) == 1
    assert sum(pi.values()) == 1

    print(f"\nPART 2: TESTING THE MODEL  (observed colours: {', '.join(OBSERVED)})\n")
    scores = {}
    for moods in product(STATES, repeat=len(OBSERVED)):
        p = joint_probability(moods, OBSERVED, pi, A, B)
        scores[moods] = p
        terms = [f"P(M1={moods[0]})", f"P({OBSERVED[0]}|{moods[0]})"]
        for t in range(1, 3):
            terms += [f"P({moods[t]}|{moods[t - 1]})", f"P({OBSERVED[t]}|{moods[t]})"]
        values = [pi[moods[0]], B[moods[0]][OBSERVED[0]]]
        for t in range(1, 3):
            values += [A[moods[t - 1]][moods[t]], B[moods[t]][OBSERVED[t]]]
        print(f"  {{{','.join(moods)}}}: " + " x ".join(f"{float(v):.4f}" for v in values)
              + f" = {float(p):.6f}")

    best = max(scores, key=scores.get)
    print(f"\nMost likely mood sequence: {{{','.join(best)}}}  "
          f"P = {float(scores[best]):.6f} ({scores[best]})")

    path, p = viterbi(OBSERVED, pi, A, B)
    print(f"Viterbi check:             {{{','.join(path)}}}  P = {float(p):.6f}")
    assert tuple(path) == best and p == scores[best]

    zero = [m for m, v in scores.items() if v == 0]
    print(f"\n{len(zero)} of 8 sequences have probability 0: in the data a Happy student never "
          f"wears Blue and a Sad student never wears Red, so P(B|H) = P(R|S) = 0.")


if __name__ == "__main__":
    main()
