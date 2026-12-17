# Results: Word2Vec vs FastText vs GloVe (Brown corpus)

Data: 56,780 sentences, 981,828 tokens, 40,236 words. Parameters for all models: vector_size 100, window 5, epochs 10, min_count 1 (GloVe: learning_rate 0.05, x_max 100, alpha 0.75; Word2Vec/FastText: skip-gram, negative 5, FastText n-grams 3-6).

Word frequencies in the training data: unteachable 2, teacher 84, recomputation 2, computation 10, unnaturalness 3, natural 160.

## Experiment 1: OOV words

| Word | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teachable | **no vector** (KeyError) | vector (from n-grams) | **no vector** (KeyError) |
| unteacher | **no vector** (KeyError) | vector (from n-grams) | **no vector** (KeyError) |
| supercomputer | **no vector** (KeyError) | vector (from n-grams) | **no vector** (KeyError) |
| miscomputation | **no vector** (KeyError) | vector (from n-grams) | **no vector** (KeyError) |
| unnaturally | vector (in vocab) | vector (in vocab) | vector (in vocab) |

FastText neighbours of the OOV words (vectors built from character n-grams):

| OOV word | FastText top 3 |
|---|---|
| teachable | unteachable (0.96), unimpeachable (0.91), invaluable (0.91) |
| unteacher | teacher (0.93), unteach (0.89), preacher (0.88) |
| supercomputer | amplifier (0.91), computer (0.91), metamorphosis (0.91) |
| miscomputation | elucidation (0.97), recomputation (0.97), computation (0.97) |
| unnaturally | naturally (0.97), empirically (0.92), temporally (0.92) |

## Experiment 2: rare words (cosine similarity)

| Pair | Word2Vec | FastText | GloVe |
|---|---|---|---|
| (unteachable, teacher) | 0.679 | 0.667 | -0.905 |
| (recomputation, computation) | 0.876 | 0.973 | 0.864 |
| (unnaturalness, natural) | 0.660 | 0.821 | -0.934 |

## Experiment 3: morphological relationships

Top 5 most similar to **teaching**:

| Model | Top 5 |
|---|---|
| Word2Vec | counseling (0.85), qualifications (0.84), membership (0.82), scores (0.82), skills (0.82) |
| FastText | aching (0.92), preaching (0.91), approaching (0.89), bleaching (0.89), beaching (0.88) |
| GloVe | musical (0.99), ends (0.99), management (0.99), western (0.99), scientific (0.99) |

Top 5 most similar to **computation**:

| Model | Top 5 |
|---|---|
| Word2Vec | iocs (0.92), glottochronological (0.92), glossary (0.91), sonnet (0.91), dharma (0.91) |
| FastText | compilation (0.98), recomputation (0.97), complication (0.96), dilatation (0.95), compensation (0.95) |
| GloVe | maria (0.99), claude (0.99), predicting (0.99), glamor (0.99), sore (0.99) |

Average cosine similarity inside each morphological family (all pairs of family members):

| Family | Word2Vec | FastText | GloVe |
|---|---|---|---|
| Family 1: teach, teacher, teaching, teaches | 0.692 | 0.739 | -0.074 |
| Family 2: compute, computer, computation, computed, computational | 0.787 | 0.801 | 0.141 |

## Experiment 4: morphological analogies

| Analogy | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teacher : teaching = computer : ? (expected *computing*) | **manifold** ✗<br>top 5: manifold, detection, lookup, equilibrium, viscosity | **computing** ✓<br>top 5: computing, compiling, composing, obtaining, operating | **postwar** ✗<br>top 5: postwar, sheer, cousins, brick, pupil |
| natural : naturally = quick : ? (expected *quickly*) | **efficiently** ✗<br>top 5: efficiently, surprise, nephews, bluntly, kick | **quickly** ✓<br>top 5: quickly, quickie, sickly, hotly, curtly | **suddenly** ✗<br>top 5: suddenly, gradually, helped, he, morgan |

## Extra: common words (semantic quality check)

| Word | Word2Vec | FastText | GloVe |
|---|---|---|---|
| man | boy, woman, gentleman, himself, actor | oman, wyman, madman, lyman, hangman | born, very, time, good, who |
| money | sell, debts, extra, pay, tuition | moneys, monei, honey, monel, monet | love, without, your, claim, working |
| church | congregation, student, congregational, fellowship, presbyterian | churchmen, churchyard, churchill, churchly, lurch | college, pressure, between, party, war |
| car | truck, wagon, bathroom, box, elevator | cargo, carob, cart, boxcar, caruso | running, against, house, name, toward |
