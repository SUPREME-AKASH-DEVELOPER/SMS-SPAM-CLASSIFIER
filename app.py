import html
import pickle

import streamlit as st

from words import stems

st.set_page_config(page_title="Is it spam?", page_icon="✉️")

EXAMPLES = {
    "A prize text": "WINNER!! You have been selected to receive a £900 prize. Call 09061701461 now to claim.",
    "A friend": "Hey, running ten minutes late. Can you grab us a table?",
    "A parcel text": "Your parcel is waiting. Pay the £2 fee now at the link to get your free delivery.",
}


@st.cache_resource
def load():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


def reasons(model, text, spam):
    """The words that pushed the answer hardest, in the order they mattered."""
    tfidf, bayes = model[0], model[1]
    row = tfidf.transform([text])
    gap = bayes.feature_log_prob_[1] - bayes.feature_log_prob_[0]
    names = tfidf.get_feature_names_out()
    push = sorted(((row[0, i] * gap[i], names[i]) for i in row.indices), reverse=spam)
    plain = {"longnumber": "a long number", "number": "a number"}
    return [plain.get(w, w) for p, w in push if (p > 0) == spam][:5]


st.title("Is it spam?")
st.write("Paste a text message. The model has read about 5,000 real ones and says which kind yours looks like.")

pick = st.pills("Or try one", list(EXAMPLES))
text = st.text_area("Your message", value=EXAMPLES.get(pick, ""), height=140, max_chars=2000)

if text.strip():
    model = load()
    if not stems(text) or not model[0].transform([text]).nnz:
        st.info("There are no words here the model knows. It only learned from English messages.")
    else:
        p = model.predict_proba([text])[0][1]
        spam = p >= 0.5
        sure = p if spam else 1 - p
        if sure < 0.65:
            st.header("Hard to say")
        else:
            st.header("Looks like spam" if spam else "Looks like a real message")
        st.progress(float(p), text=f"The model gives this {sure:.0%} for {'spam' if spam else 'real'}")
        why = reasons(model, text, spam)
        if why:
            st.write("What tipped it: " + ", ".join(f"**{html.escape(w)}**" for w in why))
        st.caption("It can be wrong. Never tap a link or share a code just because this says a message is real.")
