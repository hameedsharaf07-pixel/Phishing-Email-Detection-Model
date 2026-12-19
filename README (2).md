# Phishing Email Detection Model

A machine learning classifier that labels an email as **phishing** or **legitimate**.

## How it works

1. **Text features** – TF-IDF (unigrams + bigrams) on the email body/subject.
2. **Handcrafted features** – number of URLs, IP-based links, URL shorteners, `@` in URLs, urgency/credential keywords, exclamation marks, uppercase ratio, HTML forms, message length.
3. **Classifier** – Logistic Regression (`class_weight="balanced"`), which is fast, interpretable and a strong baseline for text.
4. Outputs a label and a phishing probability.

## Project structure

```
phishing_detector.py   # training + prediction (CLI)
README.md
phishing_model.joblib  # created after training
```

## Installation

```bash
pip install scikit-learn pandas numpy scipy joblib
```

## Dataset

A CSV with two columns:

| text                          | label |
|-------------------------------|-------|
| "Verify your account now..."  | 1     |
| "Meeting moved to 3 PM"       | 0     |

`1` = phishing, `0` = legitimate.

Public datasets you can use: Enron (legitimate), Nazario Phishing Corpus, and the Phishing Email datasets on Kaggle. Merge them into the format above.

## Usage

Train on your data:

```bash
python phishing_detector.py train --data emails.csv
```

Quick test with the built-in tiny demo dataset:

```bash
python phishing_detector.py train --demo
```

Predict:

```bash
python phishing_detector.py predict --text "Your account is suspended. Verify now: http://bit.ly/x"
python phishing_detector.py predict --file suspicious_email.txt
```

Example output:

```
Prediction: PHISHING  (phishing probability: 97.31%)
```

## Evaluation

Training prints precision, recall, F1 and a confusion matrix on a stratified 80/20 split. For phishing detection, prioritize **recall** on the phishing class (missed phishing is costlier than a false alarm).

## Limitations

- The `--demo` dataset is tiny and synthetic; results on it are not meaningful.
- Only analyzes text content, not headers (SPF/DKIM/DMARC), attachments, or live URL reputation.
- Attackers adapt, so retrain regularly on fresh data.

## Future improvements

- Parse email headers and sender domain features
- URL reputation / WHOIS domain age checks
- Try Random Forest, XGBoost, or transformer models (BERT)
- Simple web UI (Flask/Streamlit) or browser extension

## License

MIT – for educational use.
