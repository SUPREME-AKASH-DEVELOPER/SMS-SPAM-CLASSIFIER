"""Train the spam model from spam.csv and save it to model.pkl.

Run: python train.py
"""
import csv
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from words import stems


def messages(path="spam.csv"):
    """Every different message once. The file repeats some, which would flatter the score."""
    seen = {}
    with open(path, encoding="latin-1", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for label, text, *_ in rows:
            seen.setdefault(text.strip(), label == "spam")
    return list(seen), list(seen.values())


def model():
    return make_pipeline(TfidfVectorizer(analyzer=stems, max_features=3000), MultinomialNB(alpha=0.2))


if __name__ == "__main__":
    texts, spam = messages()
    a, b, ya, yb = train_test_split(texts, spam, test_size=0.2, random_state=2, stratify=spam)
    (ham_ok, ham_bad), (spam_missed, spam_ok) = confusion_matrix(yb, model().fit(a, ya).predict(b))
    print(f"{len(texts)} different messages, {sum(spam)} of them spam")
    print(f"Tested on {len(b)} it had never seen: {(ham_ok + spam_ok) / len(b):.1%} right")
    print(f"Caught {spam_ok} of {spam_ok + spam_missed} spam, and wrongly flagged {ham_bad} of {ham_ok + ham_bad} real messages")

    with open("model.pkl", "wb") as f:
        pickle.dump(model().fit(texts, spam), f)
    print("Saved model.pkl, trained on everything")
