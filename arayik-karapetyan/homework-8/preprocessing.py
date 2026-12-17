"""Text preprocessing shared by training and inference.

Both scripts must clean text in exactly the same way, otherwise the words of a
new document would not match the dictionary of the trained model.
"""

from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess

MODELS_DIR = "models"
MODEL_PATH = f"{MODELS_DIR}/lda_model"
DICT_PATH = f"{MODELS_DIR}/dictionary.gensim"
LABELS_PATH = f"{MODELS_DIR}/topic_labels.json"


def preprocess(text):
    """Tokenize, lowercase, remove gensim stopwords, keep words of 3+ characters."""
    tokens = simple_preprocess(text, deacc=True, min_len=3, max_len=30)  # tokenize + lowercase
    return [t for t in tokens if t not in STOPWORDS]
