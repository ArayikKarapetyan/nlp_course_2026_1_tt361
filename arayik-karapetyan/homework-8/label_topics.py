"""Part 2: give the discovered topics meaningful names.

Shows the top 20 words of every topic and asks for a name. Pressing Enter
keeps the default name ("Topic k"). The names are saved to a JSON file.

    python label_topics.py
"""

import json

from gensim.models import LdaModel

from preprocessing import LABELS_PATH, MODEL_PATH


def main():
    lda = LdaModel.load(MODEL_PATH)
    labels = {}
    for k in range(lda.num_topics):
        print(f"\nTopic {k} - top 20 words:")
        for word, p in lda.show_topic(k, topn=20):
            print(f"  {word:15s} {p:.4f}")
        default = f"Topic {k}"
        try:
            name = input(f"Name for topic {k} (Enter = keep '{default}'): ").strip()
        except EOFError:
            name = ""
        labels[str(k)] = name or default

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {LABELS_PATH}\n\nSummary:")
    for k, name in labels.items():
        top = ", ".join(w for w, _ in lda.show_topic(int(k), topn=5))
        print(f"  {k}: {name:25s} ({top})")


if __name__ == "__main__":
    main()
