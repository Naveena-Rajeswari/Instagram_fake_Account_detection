import pandas as pd
import numpy as np
import joblib

df = pd.read_csv("C:/Users/navee/OneDrive/Desktop/SDPFIX/SDP/dataset.csv")

df = df.drop_duplicates()
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["label"] = df["label"].map({"fake": 1, "real": 0})
df = df.fillna(0)

df["bio_type"] = df["bio_type"].map({
    "normal": 0,
    "creator": 1,
    "earn_money": 2,
    "spam": 3,
    "betting": 4,
    "bot": 5
}).fillna(0)

df["external_link"] = df["external_link"].map({
    "yes": 1,
    "no": 0,
    1: 1,
    0: 0
}).fillna(0)

trusted_domains = ["youtube.com", "instagram.com", "github.com", "linkedin.com", "whatsapp.com", "snapchat.com"]
suspicious_domains = ["bit.ly", "tinyurl", "earnmoney", "crypto", "bet", "loan"]

def link_features(url):
    url = str(url).lower()
    return (
        int(any(d in url for d in trusted_domains)),
        int(any(d in url for d in suspicious_domains))
    )

if "bio_link" in df.columns:
    df["is_trusted_link"], df["is_suspicious_link"] = zip(*df["bio_link"].apply(link_features))
else:
    df["is_trusted_link"] = 0
    df["is_suspicious_link"] = 0

def bio_features(bio):
    bio = str(bio).lower()
    real = sum(w in bio for w in ["youtube","creator","official"])
    spam = sum(w in bio for w in ["earn","money","bet","crypto"])
    return real, spam, len(bio)

if "bio" in df.columns:
    df["bio_real_score"], df["bio_spam_score"], df["bio_length"] = zip(*df["bio"].apply(bio_features))
else:
    df["bio_real_score"] = 0
    df["bio_spam_score"] = 0
    df["bio_length"] = 0

df["followers"] = pd.to_numeric(df.get("followers", 0), errors="coerce").fillna(0)
df["following"] = pd.to_numeric(df.get("following", 0), errors="coerce").fillna(0)
df["posts"] = pd.to_numeric(df.get("posts", 0), errors="coerce").fillna(0)
df["mutual_friends"] = pd.to_numeric(df.get("mutual_friends", 0), errors="coerce").fillna(0)
df["account_age_months"] = pd.to_numeric(df.get("account_age_months", 0), errors="coerce").fillna(0)

df["ff_ratio"] = df["followers"] / (df["following"] + 1)
df["activity_score"] = df["posts"] / (df["account_age_months"] + 1)

df["follow_rate"] = df["following"] / (df["account_age_months"] + 1)
df["post_rate"] = df["posts"] / (df["account_age_months"] + 1)
df["engagement_ratio"] = df["mutual_friends"] / (df["followers"] + 1)

df["credibility_score"] = (
    (df["followers"] > 1000).astype(int) +
    (df["posts"] > 20).astype(int) +
    (df["account_age_months"] > 6).astype(int)
)

df["link_spam_combo"] = df["is_suspicious_link"] * df["bio_spam_score"]
df["link_real_combo"] = df["is_trusted_link"] * df["bio_real_score"]

df = df.replace([np.inf, -np.inf], 0)

features = [
    "followers","following","posts","mutual_friends","account_age_months",
    "external_link","bio_type",
    "ff_ratio","activity_score",
    "is_trusted_link","is_suspicious_link",
    "bio_real_score","bio_spam_score","bio_length",
    "follow_rate","post_rate",
    "engagement_ratio","credibility_score",
    "link_spam_combo","link_real_combo"
]

X = df[features]
y = df["label"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nROC AUC Score:", roc_auc_score(y_test, y_prob))

joblib.dump(pipeline, "fake_account_model.pkl")

print("\nModel saved successfully")
