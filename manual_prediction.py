import joblib
import pandas as pd
from datetime import datetime

model = joblib.load("fake_account_model.pkl")

def calculate_account_age(join_year, join_month):
    current = datetime.now()
    return max((current.year - join_year) * 12 + (current.month - join_month), 0)

def parse_date(date_input):
    months = {
        "january":1,"february":2,"march":3,"april":4,
        "may":5,"june":6,"july":7,"august":8,
        "september":9,"october":10,"november":11,"december":12
    }
    m, y = date_input.lower().split()
    return int(y), months[m]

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

# ---------------- INPUT ----------------
followers = int(input("Followers: "))
following = int(input("Following: "))
posts = int(input("Posts: "))
mutual = int(input("Mutual Friends: "))

date = input("Join Date (April 2022): ")
year, month = parse_date(date)
age = calculate_account_age(year, month)

print("\nBio Type Options:")
print("0 = Normal | 1 = Creator | 2 = Earn Money | 3 = Spam | 4 = Betting | 5 = Bot | 6 = Empty")
bio_type = int(input("Enter bio type: "))

external = int(input("External link? (yes = 1 | no = 0): "))
link = ""
if external == 1:
    link = input("Enter link: ")

# 🔥 FIX: Skip bio input if empty
if bio_type == 6:
    bio = ""
else:
    print("Enter bio (press ENTER twice to finish):")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)
    bio = " ".join(lines)

# ---------------- FEATURE ENGINEERING ----------------

ff_ratio = followers / (following + 1)
activity_score = posts / (age + 1)

is_trusted, is_suspicious = link_features(link)
bio_real_score, bio_spam_score, bio_length = bio_features(bio)

follow_rate = following / (age + 1)
post_rate = posts / (age + 1)

# Reduce mutual impact
if mutual <= 2:
    mutual_adjusted = 0
else:
    mutual_adjusted = mutual

engagement_ratio = mutual_adjusted / (followers + 1)

credibility_score = int(followers > 1000) + int(posts > 20) + int(age > 6)

link_spam_combo = is_suspicious * bio_spam_score
link_real_combo = is_trusted * bio_real_score

# ---------------- MODEL INPUT ----------------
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

prediction = model.predict(data)[0]
probability = model.predict_proba(data)[0][1]

# ---------------- RULE-BASED CORRECTION ----------------

fake_score = 0
real_score = 0

if following > followers * 2:
    fake_score += 2

if posts == 0:
    fake_score += 2

if is_suspicious:
    fake_score += 2

if bio_spam_score > 0:
    fake_score += 1

if age < 2:
    fake_score += 1

if followers > 500 and posts > 10:
    real_score += 2

if age > 6:
    real_score += 1

if mutual > 5:
    real_score += 1

if fake_score >= 3:
    final_prediction = 1
elif real_score >= 3:
    final_prediction = 0
else:
    final_prediction = prediction

if fake_score >= 3:
    probability = max(probability, 0.75)

if real_score >= 3:
    probability = min(probability, 0.25)

# ---------------- REASONS ----------------

reasons = []

if following > followers * 2:
    reasons.append("Unnatural following behavior")

if mutual <= 2:
    reasons.append("Very weak social connection")

if posts == 0:
    reasons.append("No content activity")

if is_suspicious:
    reasons.append("Suspicious external link")

if bio_spam_score > 0:
    reasons.append("Spam-like bio content")

if age < 2:
    reasons.append("Very new account")

if followers > 500 and posts > 10:
    reasons.append("Strong content and followers")

if mutual > 5:
    reasons.append("Healthy mutual connections")

# ---------------- OUTPUT ----------------

print("\nResult")
print("Account Age:", age, "months")
print("Fake Probability:", round(probability * 100, 2), "%")
print("Prediction:", "Fake 🚨" if final_prediction else "Real ✅")

print("\nReasons:")
if reasons:
    for r in reasons:
        print("-", r)
else:
    print("No strong signals detected")