# ================================
# Hugging Face Sentiment Analysis
# Multiple Programs in One File
# ================================

import pandas as pd
from transformers import pipeline

# Load Sentiment Analysis Pipeline
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

print("=" * 60)
print("      HUGGING FACE SENTIMENT ANALYSIS PROJECT")
print("=" * 60)

# --------------------------------------------------
# Program 1 : Single Sentence Sentiment Analysis
# --------------------------------------------------
print("\n1. SINGLE SENTENCE SENTIMENT ANALYSIS")
text = input("Enter a sentence: ")

result = classifier(text)

print("\nResult")
print("Text       :", text)
print("Sentiment  :", result[0]["label"])
print("Confidence :", round(result[0]["score"] * 100, 2), "%")

# --------------------------------------------------
# Program 2 : Multiple Sentence Analysis
# --------------------------------------------------
print("\n" + "=" * 60)
print("2. MULTIPLE SENTENCE SENTIMENT ANALYSIS")
print("=" * 60)

texts = [
    "I love Artificial Intelligence.",
    "The movie was boring.",
    "The food is delicious.",
    "The service is very poor.",
    "This laptop is amazing."
]

results = classifier(texts)

for text, result in zip(texts, results):
    print("\nSentence :", text)
    print("Sentiment:", result["label"])
    print("Confidence:", round(result["score"] * 100, 2), "%")

# --------------------------------------------------
# Program 3 : Count Positive and Negative Reviews
# --------------------------------------------------
print("\n" + "=" * 60)
print("3. POSITIVE VS NEGATIVE COUNT")
print("=" * 60)

positive = 0
negative = 0

for result in results:
    if result["label"] == "POSITIVE":
        positive += 1
    else:
        negative += 1

print("Positive Reviews :", positive)
print("Negative Reviews :", negative)

# --------------------------------------------------
# Program 4 : Customer Review Analysis
# --------------------------------------------------
print("\n" + "=" * 60)
print("4. CUSTOMER REVIEW ANALYSIS")
print("=" * 60)

review = input("Enter Customer Review: ")

prediction = classifier(review)

print("\nCustomer Review :", review)
print("Prediction      :", prediction[0]["label"])
print("Confidence      :", round(prediction[0]["score"] * 100, 2), "%")

# --------------------------------------------------
# Program 5 : CSV File Sentiment Analysis
# --------------------------------------------------
print("\n" + "=" * 60)
print("5. CSV FILE SENTIMENT ANALYSIS")
print("=" * 60)

try:
    df = pd.read_csv("reviews.csv")

    sentiments = []
    confidence = []

    for review in df["Review"]:
        result = classifier(review)[0]
        sentiments.append(result["label"])
        confidence.append(round(result["score"] * 100, 2))

    df["Sentiment"] = sentiments
    df["Confidence"] = confidence

    print(df)

    df.to_csv("Sentiment_Output.csv", index=False)

    print("\nSentiment_Output.csv saved successfully.")

except FileNotFoundError:
    print("reviews.csv not found.")
    print("Create a CSV file with a column named 'Review'.")

print("\nProject Completed Successfully.")
