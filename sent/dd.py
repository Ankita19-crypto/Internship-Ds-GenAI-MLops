import pandas as pd

# Suppose df['Ratings'] is numeric (e.g., 1–5)
def rating_to_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df= pd.read_csv("cleaned_reviews.csv")
df['Sentiment'] = df['Ratings'].apply(rating_to_sentiment)

# Now you can safely do:
y = df['Sentiment']
df.to_csv('flipkart_review.csv', index=False)