# ==========================================
# HERFLOW AI - FLASK WEB APPLICATION
# Hybrid Retrieval + Neural Network
# ==========================================

from flask import Flask, make_response, render_template, request, jsonify

import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import json
import re
import os
from sklearn.metrics.pairwise import cosine_similarity

from pathlib import Path
from sentence_transformers import SentenceTransformer
from urllib.parse import urlsplit
from dotenv import load_dotenv

from auth_bridge import verify_ticket


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
load_dotenv(BASE_DIR / ".env", override=False)
HERFLOW_MAIN_ORIGIN = os.environ.get(
    "HERFLOW_MAIN_ORIGIN",
    "http://localhost:8000",
).rstrip("/")

main_origin_parts = urlsplit(HERFLOW_MAIN_ORIGIN)
if (
    main_origin_parts.scheme not in {"http", "https"}
    or not main_origin_parts.netloc
    or main_origin_parts.path
    or main_origin_parts.query
    or main_origin_parts.fragment
    or main_origin_parts.username
    or main_origin_parts.password
):
    raise ValueError("HERFLOW_MAIN_ORIGIN must be an HTTP(S) origin without a path.")


def valid_embed_ticket(ticket):
    secret = os.environ.get("HERFLOW_AI_BRIDGE_SECRET", "")
    return verify_ticket(ticket, secret) is not None


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"

    if request.endpoint == "embedded_home":
        response.headers.pop("X-Frame-Options", None)
        response.headers["Content-Security-Policy"] = (
            f"frame-ancestors {HERFLOW_MAIN_ORIGIN}"
        )
        response.headers["Cache-Control"] = "no-store"
    else:
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"

    return response


# Minimum semantic similarity for the semantic retrieval route.
SIMILARITY_THRESHOLD = 0.45
# Calibrated on the fixed bilingual evaluation set; not a confidence score.
TFIDF_SIMILARITY_THRESHOLD = 0.35

# Number of candidate answers to examine.
TOP_K = 5

# Small preference for answers matching the
# Neural Network predicted category.
CATEGORY_BONUS = 0.02

SWAHILI_LANGUAGE_MARKERS = {
    "baadhi", "baada", "bila", "damu", "daktari", "fanya", "fanyaje",
    "gani", "hapa", "hedhi", "hii", "hizo", "huwa", "huchukua",
    "hudumu", "hupata", "hutokea", "ina", "inaweza", "inamaanisha", "ikiwa",
    "je", "kabla", "kama", "kila", "kidogo", "kubwa", "kuna", "kwa",
    "kwanini", "lakini", "lini", "maumivu", "mara", "mengi", "mimba",
    "mimi", "muda", "mwezi", "miezi", "mzunguko", "mizunguko", "na",
    "naweza", "nawezaje", "ndiyo", "nina", "nini", "pedi",
    "sana", "siku", "si", "tumbo", "unaweza", "ujauzito", "ushauri",
    "wako", "wakati", "wangu", "watu", "ya", "yangu", "yoyote", "za",
    "zangu", "nikiwa", "kuwa", "ndani", "kwenye", "kujua", "zinaweza",
    "kufuatilia", "pekee"
}

MENSTRUAL_HEALTH_TOPIC_MARKERS = {
    "hedhi", "mzunguko", "mimba", "ujauzito", "ovulation", "uzazi",
    "period", "periods", "cycle", "cycles", "menstrual", "menstruation",
    "fertility", "fertile", "pms", "cramps", "pregnancy", "damu",
    "maumivu", "tumbo", "dalili", "pedi", "matiti", "uchovu", "hisia",
    "chunusi", "ovulate", "menses", "luteal", "awamu", "homoni",
    "hormones", "phases", "safe", "salama", "contraception", "sex",
    "calendar", "pad", "pads", "harufu", "muwasho", "kuwashwa",
    "ugonjwa", "herflow"
}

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


def detect_question_language(question):
    tokens = set(clean_text(question).split())
    return "sw" if tokens & SWAHILI_LANGUAGE_MARKERS else "en"


def detect_retrieval_category_hint(question):
    text = clean_text(question)
    tokens = set(text.split())

    if "pms" in tokens or "premenstrual syndrome" in text:
        return "pms"

    if (
        ("safe" in tokens and {"day", "days"}.intersection(tokens))
        or ("salama" in tokens and "siku" in tokens)
    ):
        return "fertility"

    if tokens.intersection({"pregnancy", "ujauzito", "mimba"}) and tokens.intersection(
        {"test", "kipimo", "kipime", "nipime", "kupima"}
    ):
        return "menstrual_health"

    if (
        "missed" in tokens and "period" in tokens
        and tokens.intersection({"pregnancy", "pregnant", "sign"})
    ) or (
        "kukosa hedhi" in text and tokens.intersection({"ujauzito", "mimba"})
    ):
        return "menstrual_health"

    if (
        "irregular" in tokens
        or "isiyo ya kawaida" in text
        or "usio wa kawaida" in text
    ):
        if not tokens.intersection({"fertile", "fertility", "ovulation"}):
            return "menstrual_disorders"

    if tokens.intersection({"late", "chelewa", "ikichelewa", "imechelewa", "missed"}):
        return "menstrual_disorders"

    if tokens.intersection({"heavy", "nzito"}) and tokens.intersection(
        {"period", "periods", "hedhi", "damu"}
    ):
        return "menstrual_disorders"

    if tokens.intersection({"diary", "rekodi", "record", "recording"}) and (
        tokens.intersection({"date", "dates", "tarehe", "symptom", "symptoms", "dalili"})
    ):
        return "menstrual_health"

    if (
        tokens.intersection({"mood", "hisia"})
        and "hedhi" in tokens
        and tokens.intersection({"kabla", "before"})
    ):
        return "pms"

    return None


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
    "retrieval_vectorizer.pkl",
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

print("Loading retrieval vectorizer...")

with open(
    MODEL_DIR / "retrieval_vectorizer.pkl",
    "rb"
) as file:

    retrieval_vectorizer = pickle.load(file)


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

if "language" not in df.columns:
    df["language"] = "en"

df["language"] = df["language"].fillna("en").astype(str).str.strip().str.lower()
if not df["language"].isin({"en", "sw"}).all():
    raise ValueError("Retrieval database contains an unsupported language value.")


# Remove rows with missing retrieval information.

df = df.dropna(
    subset=required_columns
).reset_index(drop=True)

if "cleaned_question" not in df.columns:
    df["cleaned_question"] = df["question"].apply(clean_text)


if df.empty:

    raise ValueError(
        "The retrieval database contains no valid records."
    )

tfidf_embeddings = retrieval_vectorizer.transform(
    df["cleaned_question"]
)

if tfidf_embeddings.shape[0] != len(df):

    raise ValueError(
        "TF-IDF embeddings do not match retrieval database rows.\n"
        "Please run train.py again."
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
# 6. BILINGUAL RETRIEVAL
# ==========================================

def retrieve_answer(question, predicted_category):
    """
    Search the retrieval database using TF-IDF for Swahili/mixed
    queries and Sentence Transformers for English queries.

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

    preferred_language = detect_question_language(question)
    language_indices = np.flatnonzero(
        df["language"].to_numpy() == preferred_language
    )
    if not len(language_indices):
        language_indices = np.arange(len(df))

    category_hint = detect_retrieval_category_hint(question)
    if category_hint:
        hinted_indices = language_indices[
            df.iloc[language_indices]["category"].to_numpy() == category_hint
        ]
        if len(hinted_indices):
            language_indices = hinted_indices

    if preferred_language == "sw":
        question_tokens = set(clean_text(question).split())
        if not question_tokens.intersection(MENSTRUAL_HEALTH_TOPIC_MARKERS):
            return None

        tfidf_question = retrieval_vectorizer.transform(
            [clean_text(question)]
        )
        tfidf_scores = cosine_similarity(
            tfidf_question,
            tfidf_embeddings[language_indices]
        ).ravel()

        candidate_count = min(TOP_K, len(language_indices))
        candidate_positions = np.argsort(tfidf_scores)[-candidate_count:][::-1]
        ranked_candidates = []

        for position in candidate_positions:
            row = df.iloc[int(language_indices[position])]
            category_bonus = (
                CATEGORY_BONUS
                if str(row["category"]) == predicted_category
                else 0.0
            )
            ranked_candidates.append((
                float(tfidf_scores[position]) + category_bonus,
                int(position)
            ))

        ranked_candidates.sort(reverse=True)
        best_position = ranked_candidates[0][1]
        best_tfidf_score = float(tfidf_scores[best_position])

        tfidf_threshold = (
            0.25 if category_hint else TFIDF_SIMILARITY_THRESHOLD
        )

        if best_tfidf_score >= tfidf_threshold:
            best_index = int(language_indices[best_position])
            best_match = df.iloc[best_index]

            return {
                "answer": str(best_match["answer"]),
                "category": str(best_match["category"]),
                "source": str(best_match["source"]),
                "matched_question": str(best_match["question"]),
                "answer_language": str(best_match.get("language", "en")),
                "similarity": best_tfidf_score,
                "ranking_score": best_tfidf_score,
                "retrieval_method": "tfidf",
                "relevance_threshold": tfidf_threshold
            }

    candidate_count = min(TOP_K, len(language_indices))
    candidate_indices = language_indices[
        np.argsort(similarities[language_indices])[-candidate_count:][::-1]
    ]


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

        "answer_language": str(best_match.get("language", "en")),

        "similarity": best_candidate["semantic_score"],

        "ranking_score": best_candidate["final_score"],

        "retrieval_method": "semantic",

        "relevance_threshold": SIMILARITY_THRESHOLD

    }


# ==========================================
# 7. INTELLIGENT QUESTION ANSWERING
# ==========================================

def ask_herflow(question):
    """
    Main HERFLOW AI question-answering pipeline.

    1. Validate question.
    2. Predict category.
    3. Retrieve a language-appropriate answer.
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

            "answer_language": None,

            "matched_question": None

        }

    fallback_language = detect_question_language(question)
    fallback_answer = (
        "Sina jibu linalofaa kwa swali hili kwenye taarifa zangu. "
        "Jaribu kuuliza kwa namna nyingine au wasiliana na mtaalamu "
        "wa afya aliyehitimu."
        if fallback_language == "sw"
        else (
            "I could not find a suitable answer in my knowledge database. "
            "Please try asking your question differently or consult a "
            "qualified healthcare professional."
        )
    )


    # --------------------------------------
    # B. NEURAL NETWORK CLASSIFICATION
    # --------------------------------------

    classification = predict_category(
        cleaned_question
    )

    predicted_category = classification["category"]

    confidence = classification["confidence"]


    # --------------------------------------
    # C. BILINGUAL RETRIEVAL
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

            "answer": fallback_answer,

            "source": None,

            "answer_language": fallback_language,

            "matched_question": None,

            "retrieval_method": None

        }


    best_similarity = retrieval_result["similarity"]


    # --------------------------------------
    # E. RELEVANCE THRESHOLD
    # --------------------------------------

    similarity_threshold = retrieval_result.get(
        "relevance_threshold",
        TFIDF_SIMILARITY_THRESHOLD
        if retrieval_result.get("retrieval_method") == "tfidf"
        else SIMILARITY_THRESHOLD
    )

    if best_similarity < similarity_threshold:

        return {

            "success": True,

            "category": "Unknown",

            "predicted_category": predicted_category,

            "confidence": confidence,

            "similarity": best_similarity,

            "answer": fallback_answer,

            "source": None,

            "answer_language": fallback_language,

            "matched_question": None,

            "retrieval_method": retrieval_result.get("retrieval_method")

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

        "answer_language": retrieval_result["answer_language"],

        "matched_question": retrieval_result["matched_question"],

        "retrieval_method": retrieval_result.get("retrieval_method")

    }


# ==========================================
# 8. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        embedded=False,
        embed_token=None,
        parent_origin=None,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/embed", methods=["POST"])
def embedded_home():
    ticket = request.form.get("ticket", "")
    if not valid_embed_ticket(ticket):
        return "Ufikiaji umeisha. Rudi HERFLOW na ufungue HERFLOW AI tena.", 401

    response = make_response(render_template(
        "index.html",
        embedded=True,
        embed_token=ticket,
        parent_origin=HERFLOW_MAIN_ORIGIN,
    ))
    return response


# ==========================================
# 9. CHAT API
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    authorization = request.headers.get("Authorization")
    if authorization is not None:
        scheme, separator, ticket = authorization.partition(" ")
        if (
            not separator
            or scheme.lower() != "bearer"
            or not valid_embed_ticket(ticket.strip())
        ):
            return jsonify({
                "success": False,
                "reply": "Tafadhali ingia tena kwenye HERFLOW ili kuendelea."
            }), 401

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

            "answer_language": result["answer_language"],

            "matched_question": result["matched_question"],

            "retrieval_method": result.get("retrieval_method")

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

        host=os.environ.get("HERFLOW_AI_HOST", "127.0.0.1"),

        port=5000,

        debug=False

    )