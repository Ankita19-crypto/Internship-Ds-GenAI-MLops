from flask import Flask, request, jsonify
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Send a POST request with review text to get sentiment."})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    if not data or "review" not in data:
        return jsonify({"error": "No review text provided"}), 400

    review = data["review"]
    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    sentiment = "Positive" if prediction == 1 else "Negative"
    
    return jsonify({
        "review": review,
        "sentiment": sentiment
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
