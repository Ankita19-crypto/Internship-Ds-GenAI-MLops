import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, f1_score
import joblib

print("Loading cleaned dataset...")
df = pd.read_csv("cleaned_reviews.csv")
df = df.dropna(subset=['Cleaned_Review', 'Sentiment'])

X = df['Cleaned_Review']
y = df['Sentiment']

print("Vectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Multinomial Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))
print("F1-Score (Weighted):", f1_score(y_test, y_pred, average='weighted'))

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Naive Bayes model and vectorizer saved")
