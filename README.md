# Is it spam?

Paste a text message and find out whether it looks like spam, how sure the model is, and which words tipped it.

![The app calling a prize message spam, because of the words prize, claim and winner](screenshot.png)

## How good is it?

Tested on 1,032 messages it had never seen:

- **98.4%** right overall
- Caught 114 of 128 spam messages
- Wrongly flagged 2 of 904 real ones

Repeated messages are removed before testing, because seeing the same one twice would make the score look better than it is.

## Run it

You need Python 3.10 or newer.

```sh
pip install -r requirements.txt
streamlit run app.py
```

To train it again and see the scores for yourself, run `python train.py`.

## How it works

Each message becomes a list of word stems, so "winner" and "winners" count as one. Phone numbers and codes all become "a long number". Rare words count for more than common ones (TF-IDF), and a Naive Bayes model adds up the evidence.

| File | What it is |
| --- | --- |
| `app.py` | The page |
| `train.py` | Trains the model and prints the scores |
| `words.py` | Turns a message into word stems |
| `spam.csv` | The SMS Spam Collection, 5,572 labelled messages |
| `sms-spam-detection.ipynb` | The first experiments, comparing eleven kinds of model |

## Worth knowing

The messages are in English and many are from around 2005, so newer tricks can slip through. Never tap a link or share a code just because this says a message is real.
