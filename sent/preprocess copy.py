import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Run once if not downloaded
# nltk.download('stopwords')
# nltk.download('wordnet')

print("Loading dataset...")
df = pd.read_csv("flipkart_review.csv")

# Handle missing values
df['Review text'] = df['Review text'].fillna("")
df['Ratings'] = pd.to_numeric(df['Ratings'], errors='coerce')
df = df.dropna(subset=['Ratings'])

# Create Sentiment label (Binary)
df['Sentiment'] = df['Ratings'].apply(lambda x: 1 if x >= 3 else 0)

# Load NLP tools once (faster)
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("Cleaning review text...")
df['Cleaned_Review'] = df['Review text'].apply(clean_text)

df.to_csv("cleaned_reviews.csv", index=False)
print("✅ Preprocessing complete. Saved as cleaned_reviews.csv")
