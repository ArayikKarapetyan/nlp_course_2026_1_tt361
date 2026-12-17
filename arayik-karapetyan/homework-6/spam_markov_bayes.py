"""Homework 6: SMS spam classification with Markov chains and Bayes' theorem.

For each class (spam / ham) a first-order Markov chain is trained:
    log P(M | class) = log P(word1 | class) + sum log P(word_t | word_t-1, class)
and the message is classified by comparing
    log P(class | M) ~ log P(M | class) + log P(class).

    python spam_markov_bayes.py
"""

import math
import re
from collections import Counter, defaultdict

import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ("spam", "ham")


# ---------------------------------------------------------------------------
# 1. Data processing
# ---------------------------------------------------------------------------
def preprocess(text):
    """Lowercase, keep letters and digits, split into words."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def load(path="spam.csv"):
    df = pd.read_csv(path, encoding="utf-8")
    df = df.rename(columns={"Category": "label", "Message": "message"})
    df["tokens"] = df["message"].astype(str).map(preprocess)
    return df


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------
class MarkovBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # add-alpha smoothing (alpha = 1 is Laplace)

    def fit(self, token_lists, labels):
        n = len(labels)
        self.log_prior = {}
        self.first = {c: Counter() for c in CLASSES}           # initial states
        self.trans = {c: defaultdict(Counter) for c in CLASSES}  # transitions
        self.n_msgs = Counter()
        vocab = set()
        for tokens, label in zip(token_lists, labels):
            self.n_msgs[label] += 1
            vocab.update(tokens)
            if not tokens:
                continue
            self.first[label][tokens[0]] += 1
            for prev, cur in zip(tokens, tokens[1:]):
                self.trans[label][prev][cur] += 1
        for c in CLASSES:
            # log P(spam) = log(number of spam messages / total messages)
            self.log_prior[c] = math.log(self.n_msgs[c] / n)
        self.prev_totals = {c: {w: sum(nxt.values()) for w, nxt in self.trans[c].items()}
                            for c in CLASSES}
        self.V = len(vocab) + 1  # +1 for unseen words
        return self

    # Initial state probability with smoothing:
    #   P(w1 | c) = (count(messages of class c starting with w1) + a) / (N_c + a*V)
    def log_initial(self, word, c):
        a = self.alpha
        return math.log((self.first[c][word] + a) / (self.n_msgs[c] + a * self.V))

    # Transition probability with smoothing:
    #   P(w_t | w_t-1, c) = (count(w_t-1, w_t in class c) + a) / (count(w_t-1 in class c) + a*V)
    def log_transition(self, prev, cur, c):
        a = self.alpha
        num = self.trans[c][prev][cur] if prev in self.trans[c] else 0
        den = self.prev_totals[c].get(prev, 0)
        return math.log((num + a) / (den + a * self.V))

    # -----------------------------------------------------------------------
    # 3. Prediction
    # -----------------------------------------------------------------------
    def log_posterior(self, tokens, c):
        """log P(c | M) up to the constant log P(M)."""
        score = self.log_prior[c]
        if tokens:
            score += self.log_initial(tokens[0], c)
            for prev, cur in zip(tokens, tokens[1:]):
                score += self.log_transition(prev, cur, c)
        return score

    def predict_one(self, tokens):
        s, h = self.log_posterior(tokens, "spam"), self.log_posterior(tokens, "ham")
        return "spam" if s > h else "ham"

    def predict(self, token_lists):
        return [self.predict_one(t) for t in token_lists]


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    pairs = list(zip(y_true, y_pred))
    tp = sum(t == p == "spam" for t, p in pairs)
    tn = sum(t == p == "ham" for t, p in pairs)
    fp = sum(t == "ham" and p == "spam" for t, p in pairs)
    fn = sum(t == "spam" and p == "ham" for t, p in pairs)
    acc = (tp + tn) / len(pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    df = load()
    print(f"Messages: {len(df)}  (spam {sum(df.label == 'spam')}, ham {sum(df.label == 'ham')})")

    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    print(f"Train: {len(train)}  Test: {len(test)}\n")

    model = MarkovBayes(alpha=1.0).fit(train["tokens"].tolist(), train["label"].tolist())
    print(f"log P(spam) = {model.log_prior['spam']:.4f}  (P = {math.exp(model.log_prior['spam']):.4f})")
    print(f"log P(ham)  = {model.log_prior['ham']:.4f}  (P = {math.exp(model.log_prior['ham']):.4f})")
    print(f"Vocabulary size V = {model.V}")
    for c in CLASSES:
        top = model.first[c].most_common(5)
        print(f"Most common first words ({c}): " + ", ".join(f"{w} ({n})" for w, n in top))
    print()

    pred = model.predict(test["tokens"].tolist())
    m = evaluate(test["label"].tolist(), pred)
    baseline = (test["label"] == "ham").mean()
    print("Test results (add-1 smoothing)")
    print(f"  Accuracy : {m['accuracy']:.4f}   (always-ham baseline: {baseline:.4f})")
    print(f"  Spam precision {m['precision']:.4f}, recall {m['recall']:.4f}, F1 {m['f1']:.4f}")
    print("  Confusion matrix (rows = true, columns = predicted)")
    print(f"             spam   ham\n    spam   {m['tp']:5d} {m['fn']:5d}\n    ham    {m['fp']:5d} {m['tn']:5d}\n")

    # Effect of the smoothing constant. Add-1 gives a large share of the
    # probability to unseen pairs when V is large; smaller constants are
    # compared on a validation split of the training set (not the test set).
    tr, val = train_test_split(train, test_size=0.2, random_state=0, stratify=train["label"])
    print("Smoothing constant chosen on a validation split of the training data")
    best = None
    for a in [1.0, 0.5, 0.1, 0.05, 0.01]:
        mv = evaluate(val["label"].tolist(),
                      MarkovBayes(a).fit(tr["tokens"].tolist(), tr["label"].tolist())
                      .predict(val["tokens"].tolist()))
        print(f"  alpha = {a:<5} validation accuracy {mv['accuracy']:.4f}  F1 {mv['f1']:.4f}")
        if best is None or mv["accuracy"] > best[1]:
            best = (a, mv["accuracy"])
    tuned = MarkovBayes(best[0]).fit(train["tokens"].tolist(), train["label"].tolist())
    mt = evaluate(test["label"].tolist(), tuned.predict(test["tokens"].tolist()))
    print(f"  best alpha = {best[0]} -> test accuracy {mt['accuracy']:.4f}, "
          f"spam precision {mt['precision']:.4f}, recall {mt['recall']:.4f}\n")

    examples = ["Congratulations! You have won a FREE prize. Call now to claim",
                "Are we still meeting for lunch tomorrow?",
                "URGENT your account will be closed, reply YES to stop",
                "ok i will call you when i get home"]
    print("Example predictions (add-1 model)")
    for text in examples:
        t = preprocess(text)
        s, h = model.log_posterior(t, "spam"), model.log_posterior(t, "ham")
        print(f"  {model.predict_one(t):4s}  log P(spam|M)={s:8.2f}  log P(ham|M)={h:8.2f}  | {text}")

    wrong = test[[p != t for p, t in zip(pred, test["label"])]]
    print(f"\nMisclassified test messages: {len(wrong)} (first 5)")
    for label, msg in zip(wrong["label"][:5], wrong["message"][:5]):
        print(f"  true {label:4s}: {msg[:90]}")


if __name__ == "__main__":
    main()
