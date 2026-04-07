import pandas as pd 
import re 
import streamlit as st
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# ✅ cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    return text


# ✅ train model (cached)
@st.cache_resource
def train_model():

    # ✅ dataset check
    if not os.path.exists("Fake.csv") or not os.path.exists("True.csv"):
        st.error("Dataset not found. Please download Fake.csv and True.csv from README instructions.")
        st.stop()

    fake = pd.read_csv("Fake.csv")
    true = pd.read_csv("True.csv")

    fake["label"] = 0 
    true["label"] = 1 

    df = pd.concat([fake, true])
    df = df[["text", "label"]]
    df = df.dropna()
    df = df[df["text"].str.strip() != ""]
    df["text"] = df["text"].apply(clean_text)

    vectoriser = TfidfVectorizer()
    x = vectoriser.fit_transform(df["text"])
    y = df["label"]

    X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.2)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, Y_train)

    return vectoriser, model


# ✅ load model
vectoriser, model = train_model()


# ✅ UI
st.title("📰 Fake News Detector")

user_input = st.text_area("Enter news text:")

if st.button("Check"):
    cleaned = clean_text(user_input)
    vector = vectoriser.transform([cleaned])
    prediction = model.predict(vector)

    if prediction[0] == 0:
        st.error("🚨 Fake News")
    else:
        st.success("✅ Real News")