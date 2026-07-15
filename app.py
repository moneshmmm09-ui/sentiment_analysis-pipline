
# Install first:
# pip install transformers torch

from transformers import pipeline

# Load the Hugging Face sentiment analysis model
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

print("=" * 50)
print("🤖 Hugging Face Sentiment Analysis")
print("=" * 50)

while True:
    text = input("\nEnter a sentence (type 'exit' to quit): ")

    if text.lower() == "exit":
        print("👋 Thank you!")
        break

    result = sentiment_analyzer(text)

    label = result[0]["label"]
    score = result[0]["score"]

    print("\nPrediction Result")
    print("-" * 30)

    if label == "POSITIVE":
        print("😊 Sentiment : Positive")
    else:
        print("😞 Sentiment : Negative")

    print(f"📊 Confidence : {score * 100:.2f}%")
