# Emotion Detection from Text (NLP)

A beginner NLP project that predicts the emotion of a sentence.

## Steps
1. Load the data (`train.txt`, one `sentence;emotion` per line)
2. Clean the text: lowercase, remove punctuation, numbers, non-English characters and stopwords
3. Convert text to numbers using Bag of Words and TF-IDF
4. Train and compare models

## Results

| Model | Accuracy |
|---|---|
| Bag of Words + Naive Bayes | add score |
| TF-IDF + Naive Bayes | add score |
| TF-IDF + Logistic Regression | add score |

## How to run
```
pip install -r requirements.txt
```
Keep `train.txt` in the same folder, open `emotion_detection.ipynb` and click **Run All**.

## Web app
```
streamlit run app.py
```

## Tools
Python, pandas, NLTK, scikit-learn, Streamlit

## Credit
Built while learning from the NLP tutorial by Sheryians AI School.
