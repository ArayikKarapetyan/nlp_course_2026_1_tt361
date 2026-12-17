"""Armenian text preprocessing for Word2Vec.

Steps (task section 3.1):
  1. normalize Armenian characters (Unicode NFC, "եւ" -> "և", lowercase)
  2. handle dates and times (removed: 12.05.2012, 2012թ., 10:30, 1-ից ...)
  3. split into sentences (Armenian full stop "։", also . ? ! …)
  4. remove numbers and punctuation, drop the in-word marks ՞ ՛ ՜
  5. tokenize into Armenian words
Rare words (frequency < 5) are removed in count_and_filter().
"""

import re
import unicodedata
from collections import Counter

# Armenian letters: lowercase ա..ֆ (U+0561-U+0586), uppercase Ա..Ֆ, ligature և (U+0587).
ARM = "Ա-Ֆա-և"

# Question ՞, emphasis ՜ and stress ՛ marks are written inside / on top of a word
# (e.g. ինչո՞ւ, ո՜վ). They are removed so the word keeps its normal form.
IN_WORD_MARKS = re.compile("[՛՜՞]")
# Apostrophe-like characters used in names (Օ'Հարա) -> removed as well.
APOSTROPHES = re.compile("[՚'’`]")

DATE_TIME = re.compile(
    r"\d{1,2}[./]\d{1,2}[./]\d{2,4}"        # 12.05.2012, 1/2/13
    r"|\d{1,2}:\d{2}(?::\d{2})?(?:[-‐]?[" + ARM + r"]*)"  # 10:30, 10:30-ին
    r"|\d+\s*թ(?:վականի|\.)?"               # 2012թ., 2012 թվականի
    r"|\d+[-‐]?[" + ARM + r"]*"             # 1-ից, 11-ն, 5-րդ (number + case ending)
)
# Sentence ends: Armenian full stop ։ (U+0589), ASCII colon used instead of it in
# some texts, and . ? ! … ; newlines also separate paragraphs.
SENT_END = re.compile(r"[։:.!?…;\n]+")
WORD = re.compile(f"[{ARM}]+")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = text.replace("եւ", "և")              # old spelling Երեւան -> Երևան
    text = re.sub(r"\bեվ\b", "և", text)          # capital Եվ at sentence start
    text = IN_WORD_MARKS.sub("", text)
    return APOSTROPHES.sub("", text)


def split_sentences(text):
    """Text -> list of token lists (one per sentence)."""
    text = normalize(text)
    text = DATE_TIME.sub(" ", text)     # dates, times and numbers with endings
    sentences = []
    for chunk in SENT_END.split(text):
        tokens = WORD.findall(chunk)    # keeps only Armenian words: numbers,
        if len(tokens) >= 2:            # Latin text and punctuation disappear
            sentences.append(tokens)
    return sentences


def count_and_filter(sentences, min_count=5):
    """Remove words that occur fewer than min_count times in the whole corpus."""
    freq = Counter(w for s in sentences for w in s)
    keep = {w for w, c in freq.items() if c >= min_count}
    filtered = [[w for w in s if w in keep] for s in sentences]
    return [s for s in filtered if len(s) >= 2], freq, keep
