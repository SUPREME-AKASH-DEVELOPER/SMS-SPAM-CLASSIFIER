"""Turn a message into the word stems the model learns from. Shared by train.py and app.py."""
import re

from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stem = PorterStemmer().stem


def stems(text):
    out = []
    for w in re.findall(r"[a-z]+|\d+|[£$€₹]", text.lower()):
        if w.isdigit():
            out.append("longnumber" if len(w) >= 5 else "number")  # phone numbers and codes, not each one
        elif w not in ENGLISH_STOP_WORDS:
            out.append(stem(w))
    return out
