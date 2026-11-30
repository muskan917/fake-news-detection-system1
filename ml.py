"""Machine-learning module aligned with the BCSP-165 project synopsis."""
import os
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")
# Preserve negation because it can reverse the meaning of a news statement.
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "never", "no", "nor"}


def clean_text(text):
    """Lowercase, remove URLs/digits/symbols and stop-words, retaining negations."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) >= 3]
    return " ".join(words)


def load_dataset(path):
    """Load and validate CSV; reject datasets with >20% missing/unknown labels."""
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns")
    original_count = len(df)
    if original_count == 0:
        raise ValueError("The dataset is empty")
    labels = df["label"].astype(str).str.strip().str.upper()
    mapped = labels.map({"FAKE": 1, "REAL": 0, "1": 1, "0": 0})
    invalid = df["text"].isna() | df["label"].isna() | mapped.isna()
    if invalid.sum() / original_count > 0.20:
        raise ValueError("More than 20% of rows have missing text or unknown labels")
    df = df.loc[~invalid, ["text", "label"]].copy()
    df["label"] = mapped.loc[~invalid].astype(int)
    df["text"] = df["text"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["text"])
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len() > 0]
    if len(df) < 100:
        raise ValueError("At least 100 valid, unique rows are required for training")
    counts = df["label"].value_counts()
    if len(counts) != 2 or counts.min() < 10:
        raise ValueError("At least 10 FAKE and 10 REAL rows are required")
    return df


def train(csv_path):
    """Train 3 candidates; select by validation F1 and evaluate once on held-out test data."""
    df = load_dataset(csv_path)
    X, y = df["clean"], df["label"]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }
    best = None
    comparison = {}
    for name, classifier in candidates.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        validation_predictions = pipeline.predict(X_val)
        validation_f1 = f1_score(y_val, validation_predictions, zero_division=0)
        comparison[name] = {"validation_f1": float(validation_f1)}
        if best is None or validation_f1 > best[0]:
            best = (validation_f1, name, pipeline)

    # The test split is used only after model selection; it never selects the model.
    test_predictions = best[2].predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "confusion": confusion_matrix(y_test, test_predictions, labels=[0, 1]).tolist(),
    }
    joblib.dump(best[2], MODEL_PATH)
    return {"model_name": best[1], "rows": len(df), "train_rows": len(X_train),
            "validation_rows": len(X_val), "test_rows": len(X_test),
            "validation_f1": float(best[0]), **metrics, "comparison": comparison}


def model_exists():
    return os.path.exists(MODEL_PATH)


def predict(text):
    """Return (FAKE/REAL, confidence percentage)."""
    clean = clean_text(text)
    if not clean:
        raise ValueError("Please enter valid English news text")
    pipeline = joblib.load(MODEL_PATH)
    probabilities = pipeline.predict_proba([clean])[0]
    classes = list(pipeline.classes_)
    fake_probability = float(probabilities[classes.index(1)])
    if fake_probability >= 0.5:
        return "FAKE", round(fake_probability * 100, 1)
    return "REAL", round((1 - fake_probability) * 100, 1)


if __name__ == "__main__":
    import sys, json
    result = train(sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "data", "sample.csv"))
    print(json.dumps(result, indent=2))
