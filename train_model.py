
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ----------------------------------
# 1. Load dataset
# ----------------------------------

df = pd.read_csv("dataset/civic_complaints.csv")

print("Original dataset:", df.shape)

# ----------------------------------
# 2. Select required columns
# ----------------------------------

df = df[
    ["descriptor", "complaint_type", "agency_name"]
].copy()

# ----------------------------------
# 3. Handle missing values
# ----------------------------------

df = df.dropna(
    subset=["descriptor", "complaint_type"]
)

# Clean text
df["descriptor"] = (
    df["descriptor"]
    .astype(str)
    .str.lower()
    .str.strip()
)

df["complaint_type"] = (
    df["complaint_type"]
    .astype(str)
    .str.strip()
)

df["agency_name"] = (
    df["agency_name"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

# Remove empty text
df = df[df["descriptor"] != ""]

# ----------------------------------
# 4. Select top 10 categories
# ----------------------------------

top_categories = (
    df["complaint_type"]
    .value_counts()
    .head(10)
    .index
)

df = df[
    df["complaint_type"].isin(top_categories)
].copy()

print("\nSelected categories:")
print(df["complaint_type"].value_counts())

# ----------------------------------
# 5. Define input and output
# ----------------------------------

X = df["descriptor"]

y = df["complaint_type"]

# ----------------------------------
# 6. Split training and testing data
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ----------------------------------
# 7. Define algorithms
# ----------------------------------

algorithms = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        class_weight="balanced"
    )
}

results = {}
trained_models = {}

# ----------------------------------
# 8. Train and evaluate
# ----------------------------------

for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=30000,
                min_df=2
            )
        ),

        ("classifier", algorithm)
    ])

    print("\nTraining:", name)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )
    }

    results[name] = metrics
    trained_models[name] = pipeline

    print(metrics)

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

# ----------------------------------
# 9. Select best model
# ----------------------------------

best_name = max(
    results,
    key=lambda name: results[name]["F1 Score"]
)

best_model = trained_models[best_name]

print("\nBest algorithm:", best_name)

# ----------------------------------
# 10. Create agency mapping
# ----------------------------------

agency_mapping = (
    df.groupby("complaint_type")["agency_name"]
    .agg(lambda x: x.mode().iloc[0])
    .to_dict()
)

# ----------------------------------
# 11. Save model and metadata
# ----------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/civic_model.pkl"
)

metadata = {
    "best_model": best_name,
    "categories": list(best_model.classes_),
    "agency_mapping": agency_mapping,
    "metrics": results
}

with open("models/metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nModel saved successfully!")

import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_estimator(
    best_model,
    X_test,
    y_test,
    xticks_rotation="vertical"
)

plt.title("Civic Complaint Classification")
plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png"
)

plt.show()