# Malicious URL Classifier

(2026)
This project uses machine learning to check whether a URL looks safe or malicious.
The model was trained using a phishing URL dataset from Kaggle. The goal of this project was to learn how phishing detection can work using text patterns in URLs.I learned how to preprocess real datasets, normalize text inputs, extract features using TF-IDF, train and evaluate a logistic regression model, and build a small prediction tool that analyzes user-entered URLs.

## What it Does
The program looks at a URL and tries to decide if it is:
- Likely Legitimate
- Suspicious / Malicious
- Uncertain (needs further checking)

It also shows the probability that the URL is malicious so you can see how confident the model is.

## How it Works
- Loads a labeled dataset of phishing (`bad`) and legitimate (`good`) URLs
- Normalizes URLs (lowercase, strips `http://`, `https://`, and `www.`)
- Converts URLs into character-level TF-IDF features (3–5 character n-grams)
- Trains a Logistic Regression model using scikit-learn
- Trains on a random sample of **100,000** URLs and evaluates on **20,000** test URLs
- Achieves around **95.7% test accuracy**
- Provides a command-line tool to score new URLs and show how likely they are to be malicious

## Tech Used
- Python 3.14
- pandas
- scikit-learn
- joblib

## How to Run

```bash
# 1. Train the model
python train_url_model.py

# 2. Classify URLs interactively
python predict_url.py