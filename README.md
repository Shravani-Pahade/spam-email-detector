# Spam Email Detector

A simple Python spam email detector using scikit-learn and TF-IDF text features.

## Files

- `spam_detector.py` - train and predict spam/ham labels from email text.
- `sample_emails.csv` - small example dataset with spam and ham messages.
- `requirements.txt` - required Python packages.

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train a model

Use your own CSV dataset with columns `label` and `text`.

```bash
python spam_detector.py --train sample_emails.csv --model spam_model.joblib
```

This command trains a model and saves it to `spam_model.joblib`.

## Predict a message

```bash
python spam_detector.py --predict --model spam_model.joblib --text "Congratulations, you won a gift card!"
```

## Dataset format

The expected CSV format is:

```csv
label,text
spam,You have won a prize!
ham,Can we meet tomorrow?
```

## Notes

- `label` values are case-insensitive and treated as spam when they contain `spam`.
- The script prints evaluation metrics after training.
