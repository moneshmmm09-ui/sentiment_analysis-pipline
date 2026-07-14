import streamlit as st
from transformers import pipeline

# Page Configuration
st.set_page_config(
    page_title="Sentiment Analysis GenAI Bot",
    page_icon="🤖",
    layout="centered"
)

# Load Hugging Face Pipeline
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

classifier = load_model()

# Title
st.title("🤖 Sentiment Analysis GenAI Bot")
st.write("Analyze whether a review or sentence is Positive or Negative using Hugging Face Transformers.")

# Text Input
review = st.text_area(
    "Enter your Review",
    height=180,
    placeholder="Example: This movie is amazing!"
)

# Analyze Button
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):

            result = classifier(review)

            label = result[0]["label"]
            score = result[0]["score"]

            st.subheader("Prediction")

            if label == "POSITIVE":
                st.success(f"😊 Positive")
            else:
                st.error(f"😞 Negative")

            st.write(f"**Confidence:** {score*100:.2f}%")

            st.progress(float(score))

# Sidebar
st.sidebar.title("About")
st.sidebar.info(
    """
    **Model**
    - distilbert-base-uncased-finetuned-sst-2-english

    **Library**
    - Hugging Face Transformers

    **Framework**
    - Streamlit
    """
)
