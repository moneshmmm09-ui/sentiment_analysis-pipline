import streamlit as st
from transformers import pipeline

# Page Configuration
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

# Title
st.title("😊 Sentiment Analysis Project")
st.write("Enter a sentence to analyze its sentiment.")

# Load Hugging Face model
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

classifier = load_model()

# User Input
text = st.text_area(
    "Enter a sentence:",
    placeholder="Example: I love this movie!"
)

# Analyze Button
if st.button("Analyze Sentiment"):

    if text.strip():

        with st.spinner("Analyzing..."):
            result = classifier(text)

        label = result[0]["label"]
        score = result[0]["score"]

        st.subheader("Prediction")

        if label == "POSITIVE":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        st.write(f"**Sentiment:** {label}")
        st.write(f"**Confidence Score:** {score:.4f}")

    else:
        st.warning("Please enter a sentence.")
