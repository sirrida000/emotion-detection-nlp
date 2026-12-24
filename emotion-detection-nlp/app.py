import string

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


@st.cache_resource
def train_model():
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

    def clean(txt):
        txt = txt.lower().translate(str.maketrans('', '', string.punctuation))
        txt = ''.join(c for c in txt if c.isascii() and not c.isdigit())
        return ' '.join(w for w in word_tokenize(txt) if w not in stop_words)

    df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['text'].apply(clean))
    model = LogisticRegression(max_iter=1000)
    model.fit(X, df['emotion'])
    return clean, vectorizer, model


st.title("Emotion Detector")
st.write("Type a sentence in English to see its emotion.")

clean, vectorizer, model = train_model()
text = st.text_area("Your sentence", placeholder="I am so happy today")

if st.button("Predict"):
    X = vectorizer.transform([clean(text)])
    if X.nnz == 0:
        st.warning("I don't know these words. Try a longer sentence.")
    else:
        probs = model.predict_proba(X)[0]
        st.success(f"Emotion: {model.classes_[probs.argmax()]}")
        st.bar_chart(pd.Series(probs, index=model.classes_))
