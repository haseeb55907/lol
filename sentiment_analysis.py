import json
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

sid = SentimentIntensityAnalyzer()

with open('preprocessed_scripts.json', 'r', encoding='utf-8') as f:
    scripts = json.load(f)

print("Loaded scripts:")
for title, sentences in scripts.items():
    print(f"{title}: {len(sentences)} sentences")

def analyze_sentiment(sentences):
    return [sid.polarity_scores(sentence)['compound'] for sentence in sentences]

def calculate_average_sentiment(scores):
    return sum(scores) / len(scores) if scores else 0

def normalize_title(title):
    return title.lower().replace(" ", "").replace("-", "")

metadata = pd.read_csv('metadata.csv', encoding='utf-8')

if 'title' not in metadata.columns:
    raise KeyError("Error: 'title' column missing in metadata.csv")

print("\nMetadata:")
print(metadata)

average_sentiments = {}
for title, sentences in scripts.items():
    sentiment_scores = analyze_sentiment(sentences)
    normalized_title = normalize_title(title.replace(".txt", ""))
    average_sentiments[normalized_title] = calculate_average_sentiment(sentiment_scores)

print("\nAverage sentiments:")
for title, sentiment in average_sentiments.items():
    print(f"{title}: {sentiment}")

metadata['average_sentiment'] = metadata['title'].apply(lambda x: average_sentiments.get(normalize_title(x), None))

print("\nFinal metadata:")
print(metadata)

metadata.to_csv('results.csv', index=False, encoding='utf-8')
print("\nSentiment analysis completed! Results saved to 'results.csv'.")


