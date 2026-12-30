from flask import Flask, render_template, request
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load model
model = joblib.load("fake_account_model.pkl")

# ------------------ FUNCTIONS ------------------

def calculate_account_age(join_year, join_month):
    current = datetime.now()
    return max((current.year - join_year) * 12 + (current.month - join_month), 0)

def parse_date(date_input):
    months = {
        "january":1,"february":2,"march":3,"april":4,
        "may":5,"june":6,"july":7,"august":8,
        "september":9,"october":10,"november":11,"december":12
    }
    try:
        m, y = date_input.lower().split()
        return int(y), months[m]
    except:
        raise ValueError("Use format like: April 2022")

trusted_domains = ["youtube.com","instagram.com","linkedin.com","whatsapp.com","snapchat.com"]
suspicious_domains = ["bit.ly","tinyurl","crypto","bet","loan"]

def link_features(url):
    url = str(url).lower()
    return (
        int(any(d in url for d in trusted_domains)),
        int(any(d in url for d in suspicious_domains))
    )

def bio_features(bio):
    bio = str(bio).lower()
    real = sum(w in bio for w in ["youtube","creator","official"])
    spam = sum(w in bio for w in ["earn","money","bet","crypto"])
    return real, spam, len(bio)

# ------------------ ROUTES ------------------

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict_page")
def predict_page():
    return render_template("predict.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        followers = int(request.form["followers"])
        following = int(request.form["following"])
        posts = int(request.form["posts"])
        mutual = int(request.form["mutual _friends"])

        # Date parsing
        date_input = request.form["join_date"]
        year, month = parse_date(date_input)
        age = calculate_account_age(year, month)

        bio_type = int(request.form["bio_type"])
        external = int(request.form["external_link"])

        link = request.form.get("link", "")
        bio = request.form.get("bio", "")

        # -------- Feature Engineering --------
        ff_ratio = followers/(following+1)
        activity_score = posts/(age+1)

        is_trusted, is_suspicious = link_features(link)
        bio_real_score, bio_spam_score, bio_length = bio_features(bio)

        follow_rate = following/(age+1)
        post_rate = posts/(age+1)
        engagement_ratio = mutual/(followers+1)

        credibility_score = int(followers>1000) + int(posts>20) + int(age>6)

        link_spam_combo = is_suspicious * bio_spam_score
        link_real_combo = is_trusted * bio_real_score

        # -------- DataFrame --------
        data = pd.DataFrame([[followers, following, posts, mutual, age,
                              external, bio_type,
                              ff_ratio, activity_score,
                              is_trusted, is_suspicious,
                              bio_real_score, bio_spam_score, bio_length,
                              follow_rate, post_rate,
                              engagement_ratio, credibility_score,
                              link_spam_combo, link_real_combo]],
        columns=[
            "followers","following","posts","mutual_friends","account_age_months",
            "external_link","bio_type",
            "ff_ratio","activity_score",
            "is_trusted_link","is_suspicious_link",
            "bio_real_score","bio_spam_score","bio_length",
            "follow_rate","post_rate",
            "engagement_ratio","credibility_score",
            "link_spam_combo","link_real_combo"
        ])

        # -------- Prediction --------
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]
        probability = round(probability * 100, 2)

        # -------- Confidence Level --------
        if probability > 75:
            confidence = "High"
        elif probability > 50:
            confidence = "Medium"
        else:
            confidence = "Low"

        # -------- CLEAN REASONS --------
        negative_reasons = []
        positive_reasons = []

        # Fake indicators
        if following > followers * 3:
            negative_reasons.append("Following much higher than followers")

        if mutual <= 1:
            negative_reasons.append("Very low mutual connections")

        if posts == 0:
            negative_reasons.append("No posts (inactive account)")

        if is_suspicious:
            negative_reasons.append("Suspicious link detected")

        if bio_spam_score > 0:
            negative_reasons.append("Bio contains spam keywords")

        # Real indicators
        if followers > 1000:
            positive_reasons.append("Good follower count")

        if posts > 20:
            positive_reasons.append("Active posting behavior")

        if age > 6:
            positive_reasons.append("Account is older and more trustworthy")

        if external == 1 and is_trusted:
            positive_reasons.append("Uses trusted platform link")

        # Final decision
        if prediction == 1:
            reasons = negative_reasons if negative_reasons else ["Suspicious behavior detected"]
        else:
            reasons = positive_reasons if positive_reasons else ["No strong suspicious signals"]

        result = "Fake 🚨" if prediction else "Real ✅"
        color = "red" if prediction else "green"

        return render_template("result.html",
                               result=result,
                               probability=probability,
                               confidence=confidence,
                               reasons=reasons,
                               color=color,
                               age=age)

    except Exception as e:
        return render_template("result.html",
                               result=f"Error: {str(e)}",
                               color="red")

# ------------------ RUN ------------------

if __name__ == "__main__":
    app.run(debug=True)