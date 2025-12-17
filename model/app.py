import streamlit as st
import joblib
from sentence_transformers import SentenceTransformer
import torch

# Disable CUDA
torch.cuda.is_available = lambda: False

# Load models
model = SentenceTransformer('all-MiniLM-L6-v2')
clf = joblib.load('model/sentiment_classifier.pkl')
le = joblib.load('model/label_encoder.pkl')

st.title("💬 Sentiment Analysis App")
st.write("Type a comment below to predict its sentiment.")

# User input
user_input = st.text_area("Enter your comment:")

import re
def clean_text(user_input):
    text = str(user_input).lower()                # lowercase
    text = re.sub(r"http\S+|www\S+", "", text)    # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)          # remove punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()      # remove extra spaces
    return text
user_input=clean_text(user_input)

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Encode text
        emb = model.encode([user_input])
        # Predict
        pred = clf.predict(emb)
        sentiment = le.inverse_transform(pred)[0]
        st.success(f"Predicted Sentiment: **{sentiment}**")
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:grey;'>Made with ❤️ using Streamlit & Transformers</p>\n<p style='text-align:center; color:grey;'>Sushant , Ankit , Abhishek</p>",
    unsafe_allow_html=True
)