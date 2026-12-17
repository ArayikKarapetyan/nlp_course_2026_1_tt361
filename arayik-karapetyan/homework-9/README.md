# Homework 9: Armenian Word2Vec (ILUR news corpus)

| File | What it does |
|---|---|
| `preprocessing.py` | normalization, dates/times, sentence split, tokenization, rare-word removal |
| `train_word2vec.py` | reads `train/<category>/*.txt`, trains the model, saves it, runs the evaluation |
| `output.txt` | full output of one run |

```bash
pip install gensim
python train_word2vec.py --corpus path/to/ilur-news-corpus   # ~8.5 min on 8 cores
python train_word2vec.py --evaluate-only                     # reuse models/
```

The trained model (`models/word2vec_armenian.model`, ~55 MB) is not committed because of its size. The script recreates it.

## Preprocessing (3.1)

- **Normalize Armenian characters:**
  - Unicode NFC and lowercase;
  - old spelling `եւ` → `և`, and the capital `Եվ` at a sentence start → `և`;
  - the in-word marks `՞ ՛ ՜` are removed (`ինչո՞ւ` → `ինչու`), as are apostrophes.
- **Dates and times:** `12.05.2012`, `10:30`, `10:30-ին`, `2012թ.`, `2012 թվականի`, and numbers with case endings (`1-ից`, `5-րդ`) are removed.
- **Sentences:** split on the Armenian full stop `։`, plus `: . ! ? … ;` and newlines.
- **Tokens:** only Armenian letter sequences are kept, so numbers, Latin text and punctuation disappear.
- **Rare words:** frequency < 5 is removed. 65,839 of 87,836 distinct words are removed, leaving 21,997.

## Model (3.2–3.4)

gensim `Word2Vec`: `sg=1` (skip-gram), `hs=0, negative=15` (negative sampling), `vector_size=300`, `window=5`, `epochs=20`, `min_count=5`, `sample=1e-4`. Armenian Unicode is handled natively (UTF-8).

Data: 9,943 training files in 7 categories, 104,384 sentences, 1.25M tokens after filtering. 91.6% of the test-split tokens have a vector.

## Evaluation

**Nearest neighbours.** The model captures the topics of the news categories well:
- `ֆուտբոլ` → աթլետիկա, բասկետբոլ, մեսսի, ռոնալդու
- `թատրոն` → տիկնիկային, սունդուկյանի, ակադեմիական
- `ձյուն` → մառախուղ, քամի, տեղումներ
- `դրամ` → մլրդ, դեվալվացիա, եվրոյի, ստերլինգ
- `վթար` → բռնկում, փլուզում, բեռնատար

**Similarity.** Related pairs score much higher than unrelated ones:
- ձյուն–անձրև 0.66, տղամարդ–կին 0.53
- ֆուտբոլ–անձրև 0.08, թատրոն–դոլար 0.18

**Odd one out.** All 3 correct (թատրոն among sports, դոլար among cities, կառավարություն among weather words).

**Analogies.** 1/8 top-1 (տղամարդ : կին = տղա : **աղջիկ**).
- Երևան : Երևանում = Գյումրի : *ստեփանավանում*. The locative case relation is learned, but the answer is a different city.
- Capital-city analogies fail. 1.25M tokens is a small corpus: Մոսկվա and Փարիզ are rare in it, and Armenian's many case forms split each word's counts.
- A few glued tokens such as `ուշադրությունհուլիսի` come from missing spaces in the source texts.
- A larger corpus (e.g. Armenian Wikipedia) or a subword model (FastText) would help with morphology.
