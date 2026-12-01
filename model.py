import pickle
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).with_name("data.csv")


def train_model():
    data = pd.read_csv(DATA_PATH)
    required = {"text", "sleep", "screen", "label"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if len(data) < 3:
        raise ValueError("At least three labeled rows are required for a train/test split.")

    text = data["text"].fillna("").astype(str)
    numeric = data[["sleep", "screen"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    labels = data["label"]

    text_train, text_test, numeric_train, numeric_test, y_train, y_test = train_test_split(
        text, numeric, labels, test_size=0.2, random_state=42
    )

    # Fit TF-IDF on training text only to prevent vocabulary leakage from the test set.
    vectorizer = TfidfVectorizer()
    X_train = hstack([vectorizer.fit_transform(text_train), csr_matrix(numeric_train.to_numpy())])
    X_test = hstack([vectorizer.transform(text_test), csr_matrix(numeric_test.to_numpy())])

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    with open(Path(__file__).with_name("model.pkl"), "wb") as file:
        pickle.dump(model, file)
    with open(Path(__file__).with_name("vectorizer.pkl"), "wb") as file:
        pickle.dump(vectorizer, file)

    print(f"Model trained successfully. Holdout accuracy: {model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    train_model()
