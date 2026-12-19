"""
Phishing Email Detection Model
------------------------------
TF-IDF text features + handcrafted features (URLs, urgency words, etc.)
fed into Logistic Regression.

Usage:
    python phishing_detector.py train --data emails.csv
    python phishing_detector.py train --demo
    python phishing_detector.py predict --text "Your account is suspended, verify now: http://bit.ly/x"
    python phishing_detector.py predict --file email.txt

CSV format: two columns -> text,label   (label: 1 = phishing, 0 = legitimate)
"""

import argparse
import re
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

MODEL_PATH = "phishing_model.joblib"

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspended", "suspend", "locked",
    "confirm", "password", "login", "log in", "update your", "expire",
    "limited time", "act now", "security alert", "unusual activity",
    "click here", "winner", "prize", "bank", "account", "ssn", "otp", "kyc",
]
URL_RE = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.I)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}")
SHORTENERS = ("bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly")


def handcrafted_features(text: str) -> list:
    t = text.lower()
    urls = URL_RE.findall(text)
    return [
        len(urls),
        int(bool(IP_URL_RE.search(text))),
        int(any(s in u.lower() for u in urls for s in SHORTENERS)),
        int(any("@" in u for u in urls)),
        sum(w in t for w in URGENCY_WORDS),
        text.count("!"),
        sum(c.isupper() for c in text) / max(len(text), 1),
        int("<form" in t or "<input" in t),
        len(text) / 1000,
    ]


def feature_matrix(texts):
    return csr_matrix(np.array([handcrafted_features(t) for t in texts], dtype=float))


def demo_data() -> pd.DataFrame:
    phish = [
        "URGENT: Your bank account has been suspended. Verify immediately at http://192.168.4.7/login",
        "Dear customer, unusual activity detected. Click here to confirm your password: http://bit.ly/3xYz",
        "You are the winner of a $1000 prize! Act now and claim at www.prize-claim-now.com",
        "Security alert: your KYC is expiring. Update your details now or account will be locked http://sbi-kyc-update.xyz",
        "Your PayPal account is limited. Log in to restore access: http://paypa1-secure.com/verify",
        "Final notice! Confirm your OTP and card number to avoid account suspension!!!",
        "Your mailbox storage is full. Verify your email password here http://tinyurl.com/mail-fix",
        "Congratulations! You have been selected for a tax refund. Submit your SSN at http://irs-refund.top",
    ] * 10
    ham = [
        "Hi team, the meeting is moved to 3 PM tomorrow. Agenda attached.",
        "Thanks for your order. Your invoice #4821 is attached. Delivery in 3-5 days.",
        "Can you review my pull request when you get a chance? Thanks!",
        "Lunch on Friday? Let me know what works for you.",
        "Reminder: project report is due next Monday. Let me know if you need help.",
        "Here are the notes from today's class on data structures.",
        "Happy birthday! Hope you have a great day with family and friends.",
        "Your monthly newsletter: five tips for learning Python faster.",
    ] * 10
    return pd.DataFrame({"text": phish + ham, "label": [1] * len(phish) + [0] * len(ham)})


def train(data_path, demo):
    df = demo_data() if demo else pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["label"].astype(int), test_size=0.2, stratify=df["label"], random_state=42
    )

    tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                            max_features=20000, sublinear_tf=True)
    Xtr = hstack([tfidf.fit_transform(X_tr), feature_matrix(X_tr)]).tocsr()
    Xte = hstack([tfidf.transform(X_te), feature_matrix(X_te)]).tocsr()

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, y_tr)

    pred = clf.predict(Xte)
    print(classification_report(y_te, pred, target_names=["legitimate", "phishing"]))
    print("Confusion matrix:\n", confusion_matrix(y_te, pred))

    joblib.dump({"tfidf": tfidf, "clf": clf}, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    if demo:
        print("Note: demo mode uses a tiny synthetic dataset. Train on real data for real use.")


def predict(text):
    bundle = joblib.load(MODEL_PATH)
    X = hstack([bundle["tfidf"].transform([text]), feature_matrix([text])]).tocsr()
    prob = bundle["clf"].predict_proba(X)[0][1]
    label = "PHISHING" if prob >= 0.5 else "LEGITIMATE"
    print(f"Prediction: {label}  (phishing probability: {prob:.2%})")
    return prob


def main():
    p = argparse.ArgumentParser(description="Phishing Email Detection Model")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", help="CSV with columns: text,label")
    t.add_argument("--demo", action="store_true", help="use built-in tiny dataset")

    q = sub.add_parser("predict")
    q.add_argument("--text")
    q.add_argument("--file")

    a = p.parse_args()
    if a.cmd == "train":
        if not a.demo and not a.data:
            sys.exit("Provide --data emails.csv or use --demo")
        train(a.data, a.demo)
    else:
        if a.file:
            text = open(a.file, encoding="utf-8", errors="ignore").read()
        elif a.text:
            text = a.text
        else:
            sys.exit("Provide --text or --file")
        predict(text)


if __name__ == "__main__":
    main()
