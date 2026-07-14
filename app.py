import streamlit as st
import pandas as pd
from transformers import pipeline

# Load Hugging Face Sentiment Analysis Model
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

classifier = load_model()

# Page Configuration
st.set_page_config(
    page_title="Hugging Face Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

st.title("🤗 Hugging Face Sentiment Analysis")
st.write("Analyze text sentiment using the Hugging Face Transformers pipeline.")

# Sidebar
menu = st.sidebar.selectbox(
    "Select Program",
    [
        "Single Sentence",
        "Multiple Sentences",
        "Customer Review",
        "CSV File Analysis"
    ]
)

# ----------------------------------------
# Program 1: Single Sentence
# ----------------------------------------
if menu == "Single Sentence":

    st.header("Single Sentence Sentiment Analysis")

    text = st.text_area("Enter a sentence")

    if st.button("Analyze"):

        if text.strip():

            result = classifier(text)[0]

            st.success("Analysis Completed")

            st.write("**Text:**", text)
            st.write("**Sentiment:**", result["label"])
            st.write("**Confidence:**", f"{result['score']*100:.2f}%")

# ----------------------------------------
# Program 2: Multiple Sentences
# ----------------------------------------
elif menu == "Multiple Sentences":

    st.header("Multiple Sentence Analysis")

    texts = [
        "I love Artificial Intelligence.",
        "The movie was boring.",
        "The food is delicious.",
        "The service is very poor.",
        "This laptop is amazing."
    ]

    if st.button("Run Analysis"):

        results = classifier(texts)

        positive = 0
        negative = 0

        data = []

        for text, result in zip(texts, results):

            data.append({
                "Sentence": text,
                "Sentiment": result["label"],
                "Confidence": round(result["score"]*100,2)
            })

            if result["label"] == "POSITIVE":
                positive += 1
            else:
                negative += 1

        st.dataframe(pd.DataFrame(data))

        st.success(f"Positive Reviews : {positive}")
        st.error(f"Negative Reviews : {negative}")

# ----------------------------------------
# Program 3: Customer Review
# ----------------------------------------
elif menu == "Customer Review":

    st.header("Customer Review Analysis")

    review = st.text_area("Enter Customer Review")

    if st.button("Predict"):

        if review.strip():

            result = classifier(review)[0]

            st.write("### Prediction")

            st.success(result["label"])

            st.metric(
                "Confidence",
                f"{result['score']*100:.2f}%"
            )

# ----------------------------------------
# Program 4: CSV File
# ----------------------------------------
elif menu == "CSV File Analysis":

    st.header("CSV File Sentiment Analysis")

    uploaded_file = st.file_uploader(
        "Upload reviews.csv",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        sentiments = []
        confidence = []

        for review in df["Review"]:

            result = classifier(review)[0]

            sentiments.append(result["label"])
            confidence.append(round(result["score"]*100,2))

        df["Sentiment"] = sentiments
        df["Confidence"] = confidence

        st.dataframe(df)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results",
            csv,
            "Sentiment_Output.csv",
            "text/csv"
        )
