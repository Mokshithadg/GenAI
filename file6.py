import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from transformers import pipeline

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def analyze_sentiment(text):
    result = sentiment_pipeline(text)[0]
    return result

feedbacks = [
    "The product is amazing! I love it.",
    "It was an average experience, nothing special.",
    "I'm extremely disappointed with the service.",
    "The food was okay, but the service was slow.",
    "I had a fantastic time at the hotel. Everything was perfect!"
]

for feedback in feedbacks:
    sentiment = analyze_sentiment(feedback)
    print(f"Text: {feedback}")
    print(f"Sentiment: {sentiment['label']}, Confidence: {sentiment['score']:.2f}\n")