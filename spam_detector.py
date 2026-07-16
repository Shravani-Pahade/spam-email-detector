import argparse
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Dataset CSV must contain 'text' and 'label' columns.")
    if df['text'].isna().any() or df['label'].isna().any():
        df = df.dropna(subset=['text', 'label'])
    return df


def create_pipeline() -> Pipeline:
    return Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_df=0.9)),
        ('clf', LogisticRegression(max_iter=1000, random_state=42, solver='liblinear')),
    ])


def normalize_label(label: str) -> str:
    label_text = str(label).strip().lower()
    return 'spam' if 'spam' in label_text else 'ham'


def train_model(input_csv: str, output_model: str, test_size: float = 0.2, random_state: int = 42) -> None:
    df = load_data(input_csv)
    df['label'] = df['label'].apply(normalize_label)

    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print('Training complete.')
    print(f'Accuracy: {accuracy:.4f}')
    print('Classification report:')
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    joblib.dump(pipeline, output_model)
    print(f'Model saved to {output_model}')


def predict_text(model_path: str, text: str) -> None:
    pipeline = joblib.load(model_path)
    label = pipeline.predict([text])[0]
    if hasattr(pipeline, 'predict_proba'):
        probability = pipeline.predict_proba([text])[0]
        spam_index = list(pipeline.classes_).index('spam') if 'spam' in pipeline.classes_ else None
        if spam_index is not None:
            score = probability[spam_index]
            print(f'Prediction: {label} (spam probability: {score:.4f})')
            return
    print(f'Prediction: {label}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Spam email detector training and prediction.')
    parser.add_argument('--train', help='Path to training CSV file.')
    parser.add_argument('--model', required=True, help='Path to save or load the model.')
    parser.add_argument('--predict', action='store_true', help='Predict label for a provided text string.')
    parser.add_argument('--text', help='Text to classify when using --predict.')
    args = parser.parse_args()

    if args.train:
        train_model(args.train, args.model)
    elif args.predict:
        if not args.text:
            raise ValueError('Use --text when running --predict.')
        predict_text(args.model, args.text)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
