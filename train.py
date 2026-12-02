# ==========================================
# HERFLOW AI - NEURAL NETWORK + RETRIEVAL TRAINING
# ==========================================
#
# This script:
# 1. Trains the existing Neural Network classifier.
# 2. Evaluates TF-IDF and Sentence Transformers retrieval.
# 3. Compares both approaches on the same held-out test set.
# 4. Rebuilds the bilingual retrieval artifacts used by app.py.
#
# Run from the HERFLOW_AI project folder:
#     python train.py
#
# Required package:
#     pip install sentence-transformers
# ==========================================

import json
import os
import pickle
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Embedding,
    GlobalAveragePooling1D,
    Input,
    TextVectorization
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "herflow_master_dataset.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

MAX_WORDS = 1500
MAX_LENGTH = 20

SENTENCE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_BATCH_SIZE = 32

print("\n==========================================")
print("       HERFLOW AI TRAINING SYSTEM")
print("==========================================")


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):
    """Normalize question text for the existing TF-IDF/classifier pipeline."""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 4. LOAD AND VALIDATE DATASET
# ==========================================

print("\nLoading master dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Make sure herflow_master_dataset.csv is inside the dataset folder."
    )

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "question",
    "answer",
    "category",
    "source"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Dataset is missing required columns: {missing_columns}"
    )

if df.empty:
    raise ValueError("Dataset is empty.")

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Dataset contains missing values in required columns."
    )

for column in required_columns:
    df[column] = df[column].astype(str).str.strip()

if (df[required_columns] == "").any().any():
    raise ValueError(
        "Dataset contains empty values in required columns."
    )

if "language" not in df.columns:
    df["language"] = "en"

df["language"] = df["language"].fillna("en").astype(str).str.strip().str.lower()
df.loc[df["language"] == "", "language"] = "en"
unsupported_languages = sorted(set(df["language"]) - {"en", "sw"})
if unsupported_languages:
    raise ValueError(
        "Dataset contains unsupported language values: "
        + ", ".join(unsupported_languages)
    )

df["cleaned_question"] = df["question"].apply(clean_text)

if (df["cleaned_question"].str.len() == 0).any():
    raise ValueError(
        "Some questions became empty after text cleaning."
    )

if df["cleaned_question"].duplicated().any():
    duplicate_count = int(df["cleaned_question"].duplicated().sum())
    print(
        f"WARNING: Found {duplicate_count} duplicate cleaned questions. "
        "Review the dataset because duplicates can affect evaluation."
    )

print("Dataset loaded successfully.")
print("Total questions:", len(df))
print("Unique categories:", df["category"].nunique())


# ==========================================
# 5. ENCODE CATEGORIES
# ==========================================

print("\nEncoding categories...")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["category"])
class_names = label_encoder.classes_

print("\nAvailable categories:")
for index, category in enumerate(class_names):
    print(f"{index} = {category}")


# ==========================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

all_indices = np.arange(len(df))

train_indices, temp_indices = train_test_split(
    all_indices,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=y
)

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=y[temp_indices]
)

train_data = df.iloc[train_indices].reset_index(drop=True)
val_data = df.iloc[val_indices].reset_index(drop=True)
test_data = df.iloc[test_indices].reset_index(drop=True)

X_train_text = train_data["cleaned_question"].values
X_val_text = val_data["cleaned_question"].values
X_test_text = test_data["cleaned_question"].values

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]

print("\nDataset distribution:")
print("Total:", len(df))
print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_data))


# ==========================================
# 7. TRAIN NEURAL NETWORK CLASSIFIER
# ==========================================

print("\n==========================================")
print("       NEURAL NETWORK TRAINING")
print("==========================================")

print("\nPreparing text vectorization...")

vectorizer = TextVectorization(
    max_tokens=MAX_WORDS,
    output_mode="int",
    output_sequence_length=MAX_LENGTH
)

# Fit vocabulary only on training questions.
vectorizer.adapt(X_train_text)

X_train = vectorizer(X_train_text).numpy()
X_val = vectorizer(X_val_text).numpy()
X_test = vectorizer(X_test_text).numpy()

vocab_size = len(vectorizer.get_vocabulary())

print("Vocabulary size:", vocab_size)

print("\nBuilding Neural Network...")

model = Sequential([
    Input(shape=(MAX_LENGTH,)),
    Embedding(
        input_dim=vocab_size,
        output_dim=64
    ),
    GlobalAveragePooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.4),
    Dense(len(class_names), activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    filepath=str(MODEL_DIR / "herflow_best.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

print("\nStarting Neural Network training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)


# ==========================================
# 8. EVALUATE NEURAL NETWORK
# ==========================================

print("\nEvaluating Neural Network...")

best_model = tf.keras.models.load_model(
    MODEL_DIR / "herflow_best.keras"
)

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

class_probabilities = best_model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(class_probabilities, axis=1)
prediction_confidence = np.max(class_probabilities, axis=1)

print("\n==========================================")
print("       NEURAL NETWORK RESULTS")
print("==========================================")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

classification_report_text = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:\n")
print(classification_report_text)

classification_matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(class_names))
)

print("\nConfusion Matrix:")
print(classification_matrix)

classification_errors = []

for i, predicted_index in enumerate(y_pred):
    actual_category = class_names[y_test[i]]
    predicted_category = class_names[predicted_index]

    if actual_category != predicted_category:
        classification_errors.append({
            "question": test_data.iloc[i]["question"],
            "actual_category": actual_category,
            "predicted_category": predicted_category,
            "confidence_percent": round(
                float(prediction_confidence[i]) * 100, 2
            )
        })

pd.DataFrame(classification_errors).to_csv(
    MODEL_DIR / "classification_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    f"\nClassification errors saved: {len(classification_errors)}"
)


# ==========================================
# 9. TF-IDF RETRIEVAL EVALUATION
# ==========================================

print("\n==========================================")
print("       TF-IDF RETRIEVAL EVALUATION")
print("==========================================")

def create_retrieval_vectorizer():
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                lowercase=True,
                sublinear_tf=True
            )
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
                sublinear_tf=True
            )
        )
    ])


tfidf_evaluation_vectorizer = create_retrieval_vectorizer()

tfidf_train_matrix = tfidf_evaluation_vectorizer.fit_transform(
    train_data["cleaned_question"]
)

tfidf_test_matrix = tfidf_evaluation_vectorizer.transform(
    test_data["cleaned_question"]
)

tfidf_similarity_matrix = cosine_similarity(
    tfidf_test_matrix,
    tfidf_train_matrix
)

tfidf_predictions = []
tfidf_scores = []
tfidf_errors = []

for i in range(len(test_data)):
    best_index = int(np.argmax(tfidf_similarity_matrix[i]))
    best_score = float(tfidf_similarity_matrix[i][best_index])
    best_match = train_data.iloc[best_index]

    actual_category = test_data.iloc[i]["category"]
    retrieved_category = best_match["category"]

    tfidf_predictions.append(retrieved_category)
    tfidf_scores.append(best_score)

    if actual_category != retrieved_category:
        tfidf_errors.append({
            "question": test_data.iloc[i]["question"],
            "actual_category": actual_category,
            "retrieved_category": retrieved_category,
            "similarity_percent": round(best_score * 100, 2),
            "matched_question": best_match["question"],
            "retrieved_answer": best_match["answer"],
            "source": best_match["source"]
        })

tfidf_accuracy = accuracy_score(
    test_data["category"],
    tfidf_predictions
)

tfidf_average_similarity = float(np.mean(tfidf_scores))

print(
    f"\nTF-IDF Retrieval Category Accuracy: "
    f"{tfidf_accuracy * 100:.2f}%"
)
print(
    f"TF-IDF Average Similarity: "
    f"{tfidf_average_similarity * 100:.2f}%"
)
print("\nTF-IDF Retrieval Classification Report:\n")

print(classification_report(
    test_data["category"],
    tfidf_predictions,
    labels=class_names,
    zero_division=0
))

pd.DataFrame(tfidf_errors).to_csv(
    MODEL_DIR / "tfidf_retrieval_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"TF-IDF category mismatches: {len(tfidf_errors)}")


# ==========================================
# 10. SEMANTIC SEARCH EVALUATION
# ==========================================

print("\n==========================================")
print("       SEMANTIC SEARCH EVALUATION")
print("==========================================")

print("\nLoading Sentence Transformer model:")
print(SENTENCE_MODEL_NAME)

semantic_model = SentenceTransformer(SENTENCE_MODEL_NAME)

print("\nEncoding training questions...")

semantic_train_embeddings = semantic_model.encode(
    train_data["question"].tolist(),
    batch_size=SEMANTIC_BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nEncoding test questions...")

semantic_test_embeddings = semantic_model.encode(
    test_data["question"].tolist(),
    batch_size=SEMANTIC_BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Since embeddings are normalized, dot product equals cosine similarity.
semantic_similarity_matrix = np.matmul(
    semantic_test_embeddings,
    semantic_train_embeddings.T
)

semantic_predictions = []
semantic_scores = []
semantic_errors = []

for i in range(len(test_data)):
    best_index = int(np.argmax(semantic_similarity_matrix[i]))
    best_score = float(semantic_similarity_matrix[i][best_index])
    best_match = train_data.iloc[best_index]

    actual_category = test_data.iloc[i]["category"]
    retrieved_category = best_match["category"]

    semantic_predictions.append(retrieved_category)
    semantic_scores.append(best_score)

    if actual_category != retrieved_category:
        semantic_errors.append({
            "question": test_data.iloc[i]["question"],
            "actual_category": actual_category,
            "retrieved_category": retrieved_category,
            "similarity_percent": round(best_score * 100, 2),
            "matched_question": best_match["question"],
            "retrieved_answer": best_match["answer"],
            "source": best_match["source"]
        })

semantic_accuracy = accuracy_score(
    test_data["category"],
    semantic_predictions
)

semantic_average_similarity = float(np.mean(semantic_scores))

print(
    f"\nSemantic Retrieval Category Accuracy: "
    f"{semantic_accuracy * 100:.2f}%"
)
print(
    f"Semantic Average Cosine Similarity: "
    f"{semantic_average_similarity * 100:.2f}%"
)

print("\nSemantic Retrieval Classification Report:\n")

print(classification_report(
    test_data["category"],
    semantic_predictions,
    labels=class_names,
    zero_division=0
))

pd.DataFrame(semantic_errors).to_csv(
    MODEL_DIR / "semantic_retrieval_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print(f"Semantic category mismatches: {len(semantic_errors)}")


# ==========================================
# 11. COMPARE RETRIEVAL SYSTEMS
# ==========================================

print("\n==========================================")
print("       RETRIEVAL COMPARISON")
print("==========================================")

comparison = pd.DataFrame([
    {
        "system": "TF-IDF",
        "category_accuracy_percent": round(tfidf_accuracy * 100, 2),
        "average_cosine_similarity_percent": round(
            tfidf_average_similarity * 100, 2
        ),
        "category_mismatches": len(tfidf_errors)
    },
    {
        "system": "Sentence Transformers",
        "category_accuracy_percent": round(semantic_accuracy * 100, 2),
        "average_cosine_similarity_percent": round(
            semantic_average_similarity * 100, 2
        ),
        "category_mismatches": len(semantic_errors)
    }
])

print(comparison.to_string(index=False))

comparison.to_csv(
    MODEL_DIR / "retrieval_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save one row per test question to make manual review easier.
question_comparison = test_data[
    ["question", "category"]
].copy()

question_comparison["tfidf_retrieved_category"] = tfidf_predictions
question_comparison["tfidf_similarity"] = tfidf_scores
question_comparison["semantic_retrieved_category"] = semantic_predictions
question_comparison["semantic_similarity"] = semantic_scores

question_comparison.to_csv(
    MODEL_DIR / "retrieval_test_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 12. SAVE FINAL APPLICATION COMPONENTS
# ==========================================

print("\n==========================================")
print("       SAVING APPLICATION COMPONENTS")
print("==========================================")

# Save Neural Network text vectorizer and category encoder.
with open(MODEL_DIR / "vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

with open(MODEL_DIR / "label_encoder.pkl", "wb") as file:
    pickle.dump(label_encoder, file)


# Build final TF-IDF index using all approved dataset questions.
print("\nBuilding final TF-IDF retrieval index...")

final_tfidf_vectorizer = create_retrieval_vectorizer()

final_tfidf_matrix = final_tfidf_vectorizer.fit_transform(
    df["cleaned_question"]
)

with open(MODEL_DIR / "retrieval_vectorizer.pkl", "wb") as file:
    pickle.dump(final_tfidf_vectorizer, file)


# Build final semantic embeddings using all approved dataset questions.
# These are for application use, not for the held-out evaluation.
print("\nBuilding final semantic embeddings...")

final_semantic_embeddings = semantic_model.encode(
    df["question"].tolist(),
    batch_size=SEMANTIC_BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

np.save(
    MODEL_DIR / "semantic_embeddings.npy",
    final_semantic_embeddings
)


# Save the semantic model name so app.py can load the same model.
semantic_config = {
    "model_name": SENTENCE_MODEL_NAME,
    "embedding_dimension": int(final_semantic_embeddings.shape[1]),
    "normalized_embeddings": True,
    "dataset_rows": int(len(df))
}

with open(MODEL_DIR / "semantic_config.json", "w", encoding="utf-8") as file:
    json.dump(semantic_config, file, indent=4)


# Save the complete retrieval database.
retrieval_data = df[
    [
        "question",
        "answer",
        "category",
        "source",
        "language",
        "cleaned_question"
    ]
].copy()

retrieval_data.to_csv(
    MODEL_DIR / "retrieval_data.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 13. SAVE TRAINING SUMMARY
# ==========================================

summary = {
    "dataset_rows": int(len(df)),
    "language_counts": {
        language: int(count)
        for language, count in df["language"].value_counts().items()
    },
    "training_samples": int(len(train_data)),
    "validation_samples": int(len(val_data)),
    "testing_samples": int(len(test_data)),
    "number_of_categories": int(len(class_names)),
    "neural_network_test_loss": float(test_loss),
    "neural_network_test_accuracy": float(test_accuracy),
    "tfidf_category_accuracy": float(tfidf_accuracy),
    "tfidf_average_similarity": float(tfidf_average_similarity),
    "tfidf_category_mismatches": int(len(tfidf_errors)),
    "semantic_category_accuracy": float(semantic_accuracy),
    "semantic_average_similarity": float(semantic_average_similarity),
    "semantic_category_mismatches": int(len(semantic_errors)),
    "semantic_model": SENTENCE_MODEL_NAME,
    "note": (
        "Retrieval category accuracy is a proxy metric. "
        "A different category does not always mean the retrieved answer "
        "is irrelevant. Manually review retrieved answers before choosing "
        "the production retrieval system. Similarity scores from different "
        "retrieval methods are not directly comparable."
    )
}

with open(MODEL_DIR / "training_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ==========================================
# 14. FINAL RESULTS
# ==========================================

print("\n==========================================")
print("       HERFLOW AI TRAINING SUMMARY")
print("==========================================")

print("Total dataset:", len(df))
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Testing samples:", len(test_data))
print("Categories:", len(class_names))

print(f"\nNeural Network Accuracy: {test_accuracy * 100:.2f}%")
print(f"TF-IDF Category Accuracy: {tfidf_accuracy * 100:.2f}%")
print(f"Semantic Category Accuracy: {semantic_accuracy * 100:.2f}%")

print("\nSaved files:")
print("- model/herflow_best.keras")
print("- model/vectorizer.pkl")
print("- model/label_encoder.pkl")
print("- model/retrieval_vectorizer.pkl")
print("- model/retrieval_data.csv")
print("- model/semantic_embeddings.npy")
print("- model/semantic_config.json")
print("- model/classification_errors.csv")
print("- model/tfidf_retrieval_errors.csv")
print("- model/semantic_retrieval_errors.csv")
print("- model/retrieval_comparison.csv")
print("- model/retrieval_test_comparison.csv")
print("- model/training_summary.json")

print(
    "\nReview the training and bilingual evaluation reports "
    "before deploying updated model artifacts."
)

print("\nHERFLOW AI TRAINING COMPLETED!")
print("==========================================")
