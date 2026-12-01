# ==========================================
# HERFLOW AI - INTELLIGENT QUESTION ANSWERING
# ==========================================

# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import re

from sklearn.metrics.pairwise import cosine_similarity


print("\nLoading HERFLOW AI...")


# ==========================================
# 2. CONFIGURATION
# ==========================================

SIMILARITY_THRESHOLD = 0.50


# ==========================================
# 3. LOAD TRAINED COMPONENTS
# ==========================================

model = tf.keras.models.load_model(
    "model/herflow_best.keras"
)

with open("model/vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


with open("model/label_encoder.pkl", "rb") as file:
    label_encoder = pickle.load(file)


with open("model/retrieval_vectorizer.pkl", "rb") as file:
    retrieval_vectorizer = pickle.load(file)


df = pd.read_csv("model/retrieval_data.csv")

retrieval_matrix = retrieval_vectorizer.transform(
    df["cleaned_question"]
)


print("HERFLOW AI loaded successfully!")


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 5. ASK HERFLOW AI
# ==========================================

def ask_herflow(question):

    cleaned_question = clean_text(question)

    # --------------------------------------
    # A. VALIDATE INPUT
    # --------------------------------------

    if not cleaned_question:

        return {
            "category": "Unknown",
            "predicted_category": "Unknown",
            "confidence": 0,
            "similarity": 0,
            "answer": "Please enter a valid question.",
            "source": "None"
        }


    # --------------------------------------
    # B. NEURAL NETWORK CLASSIFICATION
    # --------------------------------------

    processed_question = vectorizer(
        [cleaned_question]
    )

    predictions = model.predict(
        processed_question,
        verbose=0
    )

    predicted_index = np.argmax(predictions[0])

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]


    # --------------------------------------
    # C. TF-IDF QUESTION RETRIEVAL
    # --------------------------------------

    question_vector = retrieval_vectorizer.transform(
        [cleaned_question]
    )

    similarities = cosine_similarity(
        question_vector,
        retrieval_matrix
    )[0]

    best_match_index = int(
        np.argmax(similarities)
    )

    best_similarity = float(
        similarities[best_match_index]
    )

    best_match = df.iloc[best_match_index]


    # --------------------------------------
    # D. OUT-OF-DOMAIN FILTER
    # --------------------------------------

    if best_similarity < SIMILARITY_THRESHOLD:

        return {
            "category": "Unknown",

            "predicted_category": predicted_category,

            "confidence": confidence,

            "similarity": best_similarity,

            "answer": (
                "I'm not confident that this question is related "
                "to menstrual health. Please ask a question about "
                "menstruation, menstrual cycles, ovulation, fertility "
                "or menstrual health."
            ),

            "source": "None"
        }


    # --------------------------------------
    # E. RETURN BEST MATCH
    # --------------------------------------

    return {

        "category": best_match["category"],

        "predicted_category": predicted_category,

        "confidence": confidence,

        "similarity": best_similarity,

        "answer": best_match["answer"],

        "source": best_match["source"],

        "matched_question": best_match["question"]

    }


# ==========================================
# 6. INTERACTIVE TESTING
# ==========================================

print("\n==========================================")
print("              HERFLOW AI")
print("       Menstrual Health Assistant")
print("==========================================")

print("\nAsk me a menstrual health question.")

print("Type 'exit' to close.\n")


while True:

    question = input("You: ").strip()

    if question.lower() == "exit":

        print("\nHERFLOW AI: Goodbye!")

        break


    if not question:

        print("Please enter a question.\n")

        continue


    result = ask_herflow(question)


    print("\nHERFLOW AI")

    print("Category:", result["category"])

    print(
        "Neural Network Prediction:",
        result["predicted_category"]
    )

    print(
        "Neural Network Confidence:",
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        "Question Similarity:",
        f"{result['similarity'] * 100:.2f}%"
    )


    print("\nAnswer:")

    print(result["answer"])


    if result["source"] != "None":

        print("\nSource:", result["source"])


    if "matched_question" in result:

        print(
            "Matched Question:",
            result["matched_question"]
        )


    print("\n" + "-" * 50 + "\n")