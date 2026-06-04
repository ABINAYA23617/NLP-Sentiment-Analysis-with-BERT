from flask import Flask, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from nltk.corpus import movie_reviews
import nltk

# Download NLTK movie reviews if not already
nltk.download('movie_reviews')

app = Flask(__name__)

# ===================== NLTK Sentiment Model =====================
def load_data():
    documents = [(movie_reviews.raw(fileid), category)
                 for category in movie_reviews.categories()
                 for fileid in movie_reviews.fileids(category)]
    texts, labels = zip(*documents)
    return texts, labels

def create_pipeline():
    texts, labels = load_data()
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    model.fit(texts, labels)
    return model

# Create the sentiment analysis model at runtime
model = create_pipeline()

# ===================== Flask Routes =====================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form['tweet']
    if not user_input.strip():
        return render_template('index.html', error="Please enter some text.")
    
    prediction = model.predict([user_input])[0]
    return render_template('result.html', tweet=user_input, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
