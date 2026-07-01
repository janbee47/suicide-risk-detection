import warnings
warnings.filterwarnings("ignore")


from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
with open("suicide_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form["text"]

    vector = tfidf.transform([text])

    prediction = model.predict(vector)[0]

    confidence = 90.0

    if hasattr(model, "predict_proba"):
        confidence = round(
            max(model.predict_proba(vector)[0]) * 100,
            2
        )

    word_count = len(text.split())

    if prediction == 1:

        result = "Potential Suicide Risk Indicators Found"
        status = "risk"

        tips = [
            "Talk with a trusted friend, family member, teacher, or counselor.",
            "Stay connected with supportive people around you.",
            "Take breaks and avoid complete isolation.",
            "Focus on small daily goals and routines.",
            "Seek professional support if distress continues."
        ]

    else:

        result = "No Significant Suicide Risk Indicators Found"
        status = "safe"

        tips = [
            "Maintain healthy sleep and exercise habits.",
            "Stay connected with friends and family.",
            "Practice stress-management techniques.",
            "Keep a positive daily routine.",
            "Continue engaging in activities you enjoy."
        ]

    return render_template(
        "index.html",
        result=result,
        status=status,
        confidence=confidence,
        words=word_count,
        tips=tips,
        original_text=text
    )


if __name__ == "__main__":
    app.run(debug=True)