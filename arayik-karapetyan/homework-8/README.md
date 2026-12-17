# Homework 8: LDA topic modeling (20 Newsgroups)

| File | Part | What it does |
|---|---|---|
| `preprocessing.py` | shared | tokenize, lowercase, remove gensim stopwords, keep words of 3+ characters; model paths |
| `train_lda.py` | 1 | first 1000 training documents (headers/footers/quotes removed) → dictionary (`no_below=5`, `no_above=0.5`) → BoW → LDA (K=10, passes=15, alpha/eta = auto) → `models/` |
| `label_topics.py` | 2 | shows the top 20 words of every topic, asks for a name (Enter keeps `Topic k`), saves `models/topic_labels.json` |
| `inference.py` | 3 | loads model + dictionary + labels, preprocesses a new text the same way, prints the 3 most likely topics with percentages |

```bash
pip install gensim scikit-learn
python train_lda.py
python label_topics.py
python inference.py                      # the 5 sample documents
python inference.py "your own text here"
```

Outputs: `output_train.txt`, `output_labels.txt`, `output_inference.txt`.

## Results

- 1000 documents, 80,249 tokens. The vocabulary shrinks from 18,376 to 2,544 words after `filter_extremes`. 30 documents become empty because they contained only quoted text.
- `random_state=42` gave the best c_v coherence of the seeds tried: 0.427 (other seeds: 0.37–0.427).

| # | Label | Top words |
|---|---|---|
| 0 | Sports (Hockey/Baseball) | period, play, power, vancouver, scoring, chicago, pittsburgh |
| 1 | Software & Technical Questions | problem, windows, software, code, source |
| 2 | Computers & Files (Windows/Disk) | program, files, disk, windows, file, image |
| 3 | Christianity & Bible | jesus, god, matthew, christian |
| 4 | Health & Medicine | health, medical, insurance, spirit, holy |
| 5 | Space & NASA | space, nasa, shuttle, mission, launch, orbit |
| 6 | Mixed: Reviews & Israel | good, excellent, missing, israel, games, land |
| 7 | For Sale & Hardware Ads | mail, card, sale, video, interested |
| 8 | Politics & Armenian Genocide | armenian, turkish, government, genocide, soviet |
| 9 | Religion & Philosophy (Arguments) | argument, true, believe, truth, conclusion |

## Sample documents

| Document | Top topic |
|---|---|
| GPU / graphics card | Software & Technical Questions 43%, For Sale & Hardware Ads 32%, Space & NASA 22% |
| Exoplanet discovery | Mixed: Reviews & Israel 70%, Politics 25% |
| Basketball championship | Mixed: Reviews & Israel 83% |
| Congress healthcare bill | Politics & Armenian Genocide 74% |
| Italian cooking | Health & Medicine 48%, Religion & Philosophy 45% |

**Observations:**
- The politics and hardware documents land on sensible topics.
- The short sample texts share only 5–12 words with the dictionary.
- Some topics mix themes, because 1000 documents from 20 newsgroups split into only 10 topics (about 50 documents per newsgroup). For example, topic 6 contains the generic words "good, excellent, new", so the basketball and science texts are pulled there instead of to topics 0 or 5.
- Cooking has no newsgroup at all, so its distribution is spread out.
- More documents, or K = 20, would give cleaner topics.
