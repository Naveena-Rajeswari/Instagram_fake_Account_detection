import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("C:/Users/navee/OneDrive/Desktop/SDPFIX/SDP/dataset.csv")

df = df.drop_duplicates()
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Label encoding
df["label"] = df["label"].map({"fake": 1, "real": 0})
df = df.fillna(0)

# Encode bio_type
df["bio_type"] = df["bio_type"].map({
    "normal": 0,
    "creator": 1,
    "earn_money": 2,
    "spam": 3,
    "betting": 4,
    "bot": 5
}).fillna(0)

# Encode external_link
df["external_link"] = df["external_link"].map({
    "yes": 1,
    "no": 0,
    1: 1,
    0: 0
}).fillna(0)

# =========================
# LINK FEATURES
# =========================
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

# =========================
# BIO FEATURES
# =========================
def bio_features(bio):
    bio = str(bio).lower()
    real = sum(w in bio for w in ["youtube", "creator", "official"])
    spam = sum(w in bio for w in ["earn", "money", "bet", "crypto"])
    return real, spam, len(bio)

if "bio" in df.columns:
    df["bio_real_score"], df["bio_spam_score"], df["bio_length"] = zip(*df["bio"].apply(bio_features))
else:
    df["bio_real_score"] = 0
    df["bio_spam_score"] = 0
    df["bio_length"] = 0

# =========================
# NUMERIC FEATURES
# =========================
df["followers"] = pd.to_numeric(df.get("followers", 0), errors="coerce").fillna(0)
df["following"] = pd.to_numeric(df.get("following", 0), errors="coerce").fillna(0)
df["posts"] = pd.to_numeric(df.get("posts", 0), errors="coerce").fillna(0)
df["mutual_friends"] = pd.to_numeric(df.get("mutual_friends", 0), errors="coerce").fillna(0)
df["account_age_months"] = pd.to_numeric(df.get("account_age_months", 0), errors="coerce").fillna(0)

# Feature engineering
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

# =========================
# FEATURES
# =========================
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

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("fake_account_model.pkl")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted Real", "Predicted Fake"],
            yticklabels=["Actual Real", "Actual Fake"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],"--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend()
plt.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# FEATURE IMPORTANCE
# =========================
importances = model.named_steps["model"].feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)

plt.figure()
feat_imp.head(10).plot(kind="barh")
plt.gca().invert_yaxis()
plt.title("Top Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# PRECISION-RECALL CURVE
# =========================
precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.figure()
plt.plot(recall, precision)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.savefig("precision_recall_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# CLASS DISTRIBUTION
# =========================
plt.figure()
y.value_counts().plot(kind="bar")
plt.xticks([0,1], ["Real","Fake"], rotation=0)
plt.title("Class Distribution")
plt.xlabel("Class Labels")
plt.ylabel("Count")
plt.savefig("class_distribution.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# CORRELATION HEATMAP
# =========================
plt.figure(figsize=(10,8))
sns.heatmap(df[features].corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.xlabel("Features")
plt.ylabel("Features")
plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nAll graphs generated successfully!")