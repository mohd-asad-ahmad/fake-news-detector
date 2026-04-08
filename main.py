#MY Rough program 
import pandas as pd 
import re 
#from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
vectoriser = TfidfVectorizer()
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0 
true["label"] = 1 

df = pd.concat([fake,true])
# print(df.shape)
# print(df.head())
# print(df.columns)

df= df[["text","label"]]
#remove nulls 
df = df.dropna()
#remove empty text 
df = df[df["text"].str.strip()!= ""]
#lowercase 
df["text"]= df["text"].str.lower()
#remove special charectors 
df["text"]= df["text"].apply(lambda x: re.sub(r'[^a-zA-Z]',' ',x))



x = vectoriser.fit_transform(df["text"]) 
y = df["label"]
print(x.shape)

X_train, X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train,Y_train)

y_pred = model.predict(X_test)
print("Accuracy: ", accuracy_score(Y_test,y_pred))

user_input = ["The government announced a new policy today"]

user_input_clean = [re.sub(r'[^a-zA-Z ]', ' ', text.lower()) for text in user_input]

user_vector = vectoriser.transform(user_input_clean)

prediction = model.predict(user_vector)

print("Prediction:", prediction)


import streamlit as st
import re

st.title("📰 Fake News Detector")
st.text_area(" This is a patform which will help you to filter fake news from your day !")

user_input = st.text_area("Enter news text:")

if st.button("Check"):
    cleaned = re.sub(r'[^a-zA-Z ]', ' ', user_input.lower())
    vector = vectoriser.transform([cleaned])
    prediction = model.predict(vector)

    if prediction[0] == 0:
        st.error("🚨 Fake News")
    else:
        st.success("✅ Real News")
