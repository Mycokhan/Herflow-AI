# ==========================================
# HERFLOW AI - FLASK WEB APPLICATION
# Semantic Search + Neural Network
# ==========================================

from flask import Flask, render_template, request, jsonify

import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import json
import re

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# Minimum semantic similarity required.
# This is an initial threshold and must be evaluated
# using real test questions before production use.
SIMILARITY_THRESHOLD = 0.45

# Number of candidate answers to examine.
TOP_K = 5

# Small preference for answers matching the
# Neural Network predicted category.
CATEGORY_BONUS = 0.02

SENTENCE_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 2. TEXT PREPROCESSING
# ==========================================

def clean_text(text):
    """
    Normalize text for Neural Network classification.
    """

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==========================================
# 3. LOAD TRAINED AI COMPONENTS
# ==========================================

print("\n==========================================")
print("          LOADING HERFLOW AI")
print("==========================================")


# Required model files

required_files = [
    "herflow_best.keras",
    "vectorizer.pkl",
    "label_encoder.pkl",
    "retrieval_data.csv",
    "semantic_embeddings.npy",
    "semantic_config.json"
]


# Check whether required files exist.

for filename in required_files:

    file_path = MODEL_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"\nRequired AI file not found:\n{file_path}\n\n"
            "Please run your training script first:\n"
            "python train_model.py"
        )


# ------------------------------------------
# A. LOAD NEURAL NETWORK
# ------------------------------------------

print("\nLoading Neural Network...")

model = tf.keras.models.load_model(
    MODEL_DIR / "herflow_best.keras"
)


# ------------------------------------------
# B. LOAD TEXT VECTORIZER
# ------------------------------------------

print("Loading text vectorizer...")

with open(
    MODEL_DIR / "vectorizer.pkl",
    "rb"
) as file:

    vectorizer = pickle.load(file)


# ------------------------------------------
# C. LOAD CATEGORY ENCODER
# ------------------------------------------

print("Loading category encoder...")

with open(
    MODEL_DIR / "label_encoder.pkl",
    "rb"
) as file:

    label_encoder = pickle.load(file)


# ------------------------------------------
# D. LOAD RETRIEVAL DATABASE
# ------------------------------------------

print("Loading retrieval database...")

df = pd.read_csv(
    MODEL_DIR / "retrieval_data.csv"
)


# Validate retrieval database.

required_columns = [
    "question",
    "answer",
    "category",
    "source"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing retrieval database column: {column}"
        )


# Remove rows with missing retrieval information.

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)


if df.empty:

    raise ValueError(
        "The retrieval database contains no valid records."
    )


# ------------------------------------------
# E. LOAD SENTENCE TRANSFORMER CONFIGURATION
# ------------------------------------------

print("Loading semantic configuration...")

with open(
    MODEL_DIR / "semantic_config.json",
    "r",
    encoding="utf-8"
) as file:

    semantic_config = json.load(file)


configured_model_name = semantic_config.get(
    "model_name",
    SENTENCE_MODEL_NAME
)


# ------------------------------------------
# F. LOAD SENTENCE TRANSFORMER MODEL
# ------------------------------------------

print("\nLoading Sentence Transformer...")

semantic_model = SentenceTransformer(
    configured_model_name
)


# ------------------------------------------
# G. LOAD PRECOMPUTED EMBEDDINGS
# ------------------------------------------

print("Loading semantic embeddings...")

semantic_embeddings = np.load(
    MODEL_DIR / "semantic_embeddings.npy"
)


# Validate embedding dimensions.

if len(semantic_embeddings) != len(df):

    raise ValueError(
        "Semantic embeddings do not match retrieval database rows.\n"
        "Please run train_model.py again."
    )


if semantic_embeddings.ndim != 2:

    raise ValueError(
        "Invalid semantic embedding dimensions."
    )


expected_dimension = semantic_config.get(
    "embedding_dimension"
)

if (
    expected_dimension is not None
    and semantic_embeddings.shape[1] != expected_dimension
):

    raise ValueError(
        "Semantic embedding dimension mismatch."
    )


# Normalize embeddings to ensure cosine similarity
# can be calculated using dot product.

embedding_norms = np.linalg.norm(
    semantic_embeddings,
    axis=1,
    keepdims=True
)

semantic_embeddings = np.divide(
    semantic_embeddings,
    embedding_norms,
    out=np.zeros_like(
        semantic_embeddings,
        dtype=np.float32
    ),
    where=embedding_norms != 0
)


# ==========================================
# 4. APPLICATION STATUS
# ==========================================

print("\n==========================================")
print("       HERFLOW AI LOADED SUCCESSFULLY")
print("==========================================")

print(
    "Neural Network:",
    "Loaded"
)

print(
    "Sentence Transformer:",
    configured_model_name
)

print(
    "Available questions:",
    len(df)
)

print(
    "Available categories:",
    len(label_encoder.classes_)
)

print(
    "Embedding dimensions:",
    semantic_embeddings.shape[1]
)

print("\nHERFLOW AI IS READY!")

print("==========================================\n")


# ==========================================
# 5. NEURAL NETWORK CLASSIFICATION
# ==========================================

def predict_category(question):
    """
    Predict the category of a user's question.
    """

    cleaned_question = clean_text(question)

    processed_question = vectorizer(
        [cleaned_question]
    )

    predictions = model.predict(
        processed_question,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    return {
        "category": predicted_category,
        "confidence": confidence
    }


# ==========================================
# 6. SEMANTIC RETRIEVAL
# ==========================================

def retrieve_answer(question, predicted_category):
    """
    Search the retrieval database using Sentence Transformers.

    The Neural Network category is used as a small ranking
    preference, not as a strict filter.
    """

    # Encode the user's question.

    question_embedding = semantic_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )


    # Calculate cosine similarity.

    similarities = np.matmul(
        semantic_embeddings,
        question_embedding[0]
    )


    # Get the best semantic candidates.

    candidate_count = min(
        TOP_K,
        len(df)
    )

    candidate_indices = np.argsort(
        similarities
    )[-candidate_count:][::-1]


    # --------------------------------------
    # CATEGORY-AWARE RANKING
    # --------------------------------------

    ranked_candidates = []

    for index in candidate_indices:

        row = df.iloc[index]

        semantic_score = float(
            similarities[index]
        )

        candidate_category = str(
            row["category"]
        )


        # Give a small preference to a matching category.
        # This does not completely reject other categories.

        category_bonus = 0.0

        if candidate_category == predicted_category:

            category_bonus = CATEGORY_BONUS


        final_score = (
            semantic_score + category_bonus
        )


        ranked_candidates.append({

            "index": int(index),

            "semantic_score": semantic_score,

            "final_score": final_score,

            "category_bonus": category_bonus

        })


    # Sort candidates by final ranking score.

    ranked_candidates.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )


    if not ranked_candidates:

        return None


    best_candidate = ranked_candidates[0]

    best_index = best_candidate["index"]

    best_match = df.iloc[best_index]


    return {

        "answer": str(best_match["answer"]),

        "category": str(best_match["category"]),

        "source": str(best_match["source"]),

        "matched_question": str(best_match["question"]),

        "similarity": best_candidate["semantic_score"],

        "ranking_score": best_candidate["final_score"]

    }


# ==========================================
# 7. INTELLIGENT QUESTION ANSWERING
# ==========================================

def ask_herflow(question):
    """
    Main HERFLOW AI question-answering pipeline.

    1. Validate question.
    2. Predict category.
    3. Retrieve semantically similar answer.
    4. Check retrieval confidence.
    5. Return answer or safe fallback.
    """

    cleaned_question = clean_text(question)


    # --------------------------------------
    # A. VALIDATE INPUT
    # --------------------------------------

    if not cleaned_question:

        return {

            "success": False,

            "category": "Unknown",

            "predicted_category": "Unknown",

            "confidence": 0,

            "similarity": 0,

            "answer": "Please enter a valid question.",

            "source": None,

            "matched_question": None

        }


    # --------------------------------------
    # B. NEURAL NETWORK CLASSIFICATION
    # --------------------------------------

    classification = predict_category(
        cleaned_question
    )

    predicted_category = classification["category"]

    confidence = classification["confidence"]


    # --------------------------------------
    # C. SEMANTIC RETRIEVAL
    # --------------------------------------

    retrieval_result = retrieve_answer(
        question,
        predicted_category
    )


    # --------------------------------------
    # D. CHECK RETRIEVAL RESULT
    # --------------------------------------

    if retrieval_result is None:

        return {

            "success": True,

            "category": "Unknown",

            "predicted_category": predicted_category,

            "confidence": confidence,

            "similarity": 0,

            "answer": (
                "I could not find a suitable answer "
                "in my knowledge database. "
                "Please try asking your question differently "
                "or consult a qualified healthcare professional."
            ),

            "source": None,

            "matched_question": None

        }


    best_similarity = retrieval_result["similarity"]


    # --------------------------------------
    # E. RELEVANCE THRESHOLD
    # --------------------------------------

    if best_similarity < SIMILARITY_THRESHOLD:

        return {

            "success": True,

            "category": "Unknown",

            "predicted_category": predicted_category,

            "confidence": confidence,

            "similarity": best_similarity,

            "answer": (
                "I'm not confident that I have found "
                "a suitable answer to your question. "
                "Please try rephrasing your question or "
                "consult a qualified healthcare professional."
            ),

            "source": None,

            "matched_question": None

        }


    # --------------------------------------
    # F. RETURN RETRIEVED ANSWER
    # --------------------------------------

    return {

        "success": True,

        "category": retrieval_result["category"],

        "predicted_category": predicted_category,

        "confidence": confidence,

        "similarity": best_similarity,

        "answer": retrieval_result["answer"],

        "source": retrieval_result["source"],

        "matched_question": retrieval_result["matched_question"]

    }


# ==========================================
# 8. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==========================================
# 9. CHAT API
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    try:

        data = request.get_json(
            silent=True
        )


        # Validate JSON request.

        if not isinstance(data, dict):

            return jsonify({

                "success": False,

                "reply": "Invalid request."

            }), 400


        question = data.get(
            "message",
            ""
        )


        # Validate question type.

        if not isinstance(question, str):

            return jsonify({

                "success": False,

                "reply": "Please enter a valid question."

            }), 400


        question = question.strip()


        if not question:

            return jsonify({

                "success": False,

                "reply": "Please enter a question."

            }), 400


        if len(question) > 500:

            return jsonify({

                "success": False,

                "reply": (
                    "Your question is too long. "
                    "Please use fewer than 500 characters."
                )

            }), 400


        # ----------------------------------
        # ASK HERFLOW AI
        # ----------------------------------

        result = ask_herflow(
            question
        )


        # ----------------------------------
        # RETURN RESPONSE TO FRONTEND
        # ----------------------------------

        return jsonify({

            "success": result["success"],

            "reply": result["answer"],

            "category": result["category"],

            "predicted_category": result["predicted_category"],

            "confidence": result["confidence"],

            "similarity": result["similarity"],

            "source": result["source"],

            "matched_question": result["matched_question"]

        })


    except Exception:

        app.logger.exception(
            "HERFLOW AI processing error"
        )

        return jsonify({

            "success": False,

            "reply": (
                "Sorry, HERFLOW AI encountered an error. "
                "Please try again."
            )

        }), 500


# ==========================================
# 10. APPLICATION SETTINGS
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )