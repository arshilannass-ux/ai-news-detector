from flask import Flask, request, render_template
import pickle

# LOAD SAVED MODEL
model = pickle.load(open("model.pkl", "rb"))

# LOAD SAVED VECTORIZER
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# CREATE FLASK APP
app = Flask(__name__)

# HOME ROUTE
@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    confidence = ""

    if request.method == "POST":

        news = request.form["news"]

        # VECTORIZE INPUT
        news_vector = vectorizer.transform([news])

        # PREDICT
        prediction = model.predict(news_vector)

        # CONFIDENCE
        probability = model.predict_proba(news_vector)

        confidence = round(max(probability[0]) * 100, 2)

        # RESULT
        if prediction[0] == 0:
            result = "⚠ FAKE NEWS"
        else:
            result = "✅ REAL NEWS"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence
    )

# RUN SERVER
if __name__ == "__main__":
    app.run(debug=True)