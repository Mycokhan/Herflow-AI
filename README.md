# HERFLOW AI

### An AI-Powered Menstrual Health Education Assistant

HERFLOW AI is an educational application that helps users explore
menstruation, menstrual cycles, ovulation, fertility, menstrual
symptoms, menstrual hygiene, and related menstrual-health topics.

It combines a Flask web application, a TensorFlow/Keras Neural Network
classifier, and a TF-IDF question-retrieval system. Answers are
retrieved from a curated CSV question-and-answer dataset.

> **Health notice:** HERFLOW AI is an educational tool. It does not
> diagnose medical conditions, prescribe treatment, replace a qualified
> healthcare professional, or provide emergency care. Seek professional
> medical help for concerning symptoms.

------------------------------------------------------------------------

## Contents

-   [Objectives](#objectives)
-   [Features](#features)
-   [Technology Stack](#technology-stack)
-   [Project Structure](#project-structure)
-   [How It Works](#how-it-works)
-   [AI Architecture](#ai-architecture)
-   [Dataset](#dataset)
-   [Installation](#installation)
-   [Run the Application](#run-the-application)
-   [Train the AI](#train-the-ai)
-   [Chat API](#chat-api)
-   [Evaluation and Limitations](#evaluation-and-limitations)
-   [Future Improvements](#future-improvements)
-   [Developer](#developer)

## Objectives

-   Improve access to basic menstrual-health education.
-   Answer common questions using curated educational content.
-   Help users understand menstrual cycles, ovulation, fertility,
    symptoms, and hygiene.
-   Demonstrate the use of machine learning and web technologies in an
    educational application.

## Features

-   Interactive chat interface.
-   Neural Network prediction of the question's topic.
-   TF-IDF retrieval of the closest dataset question.
-   Display of the retrieved answer and its recorded source.
-   Similarity threshold for handling questions the system cannot
    confidently match.
-   Browser-based chat history using local storage.
-   Responsive frontend built with HTML, CSS, and JavaScript.

## Technology Stack

  -----------------------------------------------------------------------
  Technology                          Role
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Flask                               Web server and API

  TensorFlow / Keras                  Neural Network classifier

  Pandas                              Dataset handling

  NumPy                               Numerical operations

  Scikit-learn                        TF-IDF, cosine similarity, data
                                      splitting and evaluation

  Sentence Transformers               Experimental semantic-retrieval
                                      evaluation

  HTML, CSS, JavaScript               User interface

  CSV                                 Dataset storage
  -----------------------------------------------------------------------

**Implementation note:** The current `app.py` uses TF-IDF to select live
answers. The training script also evaluates Sentence Transformers and
saves semantic embeddings, but those embeddings are not used by the
current Flask chat route unless `app.py` is separately updated and
tested.

## Project Structure

``` text
Herflow_AI/
├── app.py
├── train.py                 # Or train_model.py, depending on the actual filename
├── requirements.txt
├── README.md
├── dataset/
│   ├── herflow_master_dataset.csv
│   └── archive/
├── model/
│   ├── herflow_best.keras
│   ├── vectorizer.pkl
│   ├── label_encoder.pkl
│   ├── retrieval_vectorizer.pkl
│   ├── retrieval_data.csv
│   ├── semantic_embeddings.npy
│   ├── semantic_config.json
│   ├── classification_errors.csv
│   ├── tfidf_retrieval_errors.csv
│   ├── semantic_retrieval_errors.csv
│   ├── retrieval_comparison.csv
│   ├── retrieval_test_comparison.csv
│   └── training_summary.json
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
└── venv/
```

Some report files are generated during training. The exact training
script filename should match the file present in the project folder. The
local `venv/` directory should generally not be shared or committed to
version control.

## How It Works

When a user submits a question:

1.  The frontend JavaScript sends the message as JSON to Flask's `/chat`
    endpoint.
2.  Flask validates the message and checks that it is not empty and is
    no longer than 500 characters.
3.  `clean_text()` converts text to lowercase, removes punctuation, and
    normalizes whitespace.
4.  The saved text vectorizer converts the question into token
    sequences.
5.  The Neural Network predicts a topic category and confidence score.
6.  The TF-IDF vectorizer transforms the question.
7.  Cosine similarity compares it with the questions in
    `model/retrieval_data.csv`.
8.  The application selects the question with the highest similarity.
9.  If the best similarity is below `SIMILARITY_THRESHOLD` (currently
    `0.50`), HERFLOW returns a message that it is not confident the
    question is about menstrual health.
10. Otherwise, Flask returns the matched dataset answer, category,
    source, similarity, and matched question.
11. JavaScript displays the response in the chat interface.

### Classifier and retrieval are different

The Neural Network predicts a category. TF-IDF independently finds the
closest dataset question and selects the answer. In the current
implementation, the Neural Network prediction does not choose the
answer; it is returned as additional information.

## AI Architecture

### Neural Network classifier

The training pipeline uses these main components:

-   `TextVectorization`: converts text into token sequences.
-   `Embedding`: learns numerical word representations.
-   `GlobalAveragePooling1D`: summarizes token representations.
-   `Dense`: learns patterns useful for category classification.
-   `Dropout`: helps reduce overfitting.
-   `Dense` with `softmax`: outputs probabilities for the available
    categories.

### TF-IDF retrieval

The retrieval vectorizer combines word-level features (unigrams and
bigrams) with character-level features. Cosine similarity ranks the
dataset questions against the user's question. The answer associated
with the highest-scoring question is returned when it meets the
threshold.

### Semantic retrieval experiment

The training script evaluates `sentence-transformers/all-MiniLM-L6-v2`
as an alternative retrieval approach. Its results should be manually
reviewed before choosing it for live use. Category mismatch counts alone
do not establish whether an answer is relevant or medically correct.

## Dataset

Main dataset:

``` text
dataset/herflow_master_dataset.csv
```

Required columns:

  Column       Meaning
  ------------ -----------------------------------
  `question`   Example question
  `answer`     Educational answer
  `category`   Topic label
  `source`     Recorded reference for the answer

The ten categories are:

1.  `menstruation`
2.  `menstrual_cycle`
3.  `cycle_phases`
4.  `ovulation`
5.  `fertility`
6.  `menstrual_symptoms`
7.  `pms`
8.  `menstrual_hygiene`
9.  `menstrual_disorders`
10. `menstrual_health`

Dataset quality matters. Questions should be varied, answers should
directly address the questions, and references should be checked. A
source name in the CSV does not by itself prove that the answer is
accurate.

## Installation

### Requirements

-   Python installed on the computer.
-   The project files and trained model artifacts.
-   Internet access may be needed to install dependencies or download
    the Sentence Transformers model during training.

Open a terminal in the project root.

Create a virtual environment if needed:

``` bash
python -m venv venv
```

Activate it on Windows PowerShell:

``` powershell
.\venv\Scripts\Activate.ps1
```

Or Windows Command Prompt:

``` bat
venv\Scripts\activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

If the training script uses Sentence Transformers and it is not already
listed in `requirements.txt`:

``` bash
pip install sentence-transformers
```

Before running the application, confirm that these files exist in
`model/`:

-   `herflow_best.keras`
-   `vectorizer.pkl`
-   `label_encoder.pkl`
-   `retrieval_vectorizer.pkl`
-   `retrieval_data.csv`

## Run the Application

Activate the virtual environment, then run:

``` bash
python app.py
```

The current Flask configuration uses:

``` text
http://127.0.0.1:5000
```

Open this address in a browser on the same computer.

For access from another device on the same Wi-Fi network, the Flask host
can be changed to `0.0.0.0`. Then use the computer's current local IP
address on the other device. For example:

``` text
http://192.168.1.104:5000
```

That IP is an example only. Flask's development server should not be
exposed directly to the public internet.

## Train the AI

Run the training script that actually exists in the project folder. For
example:

``` bash
python train.py
```

Or:

``` bash
python train_model.py
```

The training pipeline validates the CSV, creates
training/validation/test splits, trains the Neural Network, evaluates
retrieval approaches, and saves model artifacts and reports in `model/`.

Training does not need to be repeated many times on an unchanged
dataset. Retrain when the dataset has been meaningfully expanded or
corrected. Before replacing production model files:

1.  Back up the current `model/` folder.
2.  Review the training summary and error reports.
3.  Test questions from all ten categories.
4.  Manually check whether retrieved answers address the questions.
5.  Verify the health references and answer wording.
6.  Test how the system handles unrelated or unclear questions.

## Chat API

### `POST /chat`

Example request:

``` json
{
  "message": "What is ovulation?"
}
```

Example response shape (values are illustrative):

``` json
{
  "success": true,
  "reply": "Educational answer returned from the dataset.",
  "category": "ovulation",
  "predicted_category": "ovulation",
  "confidence": 0.91,
  "similarity": 0.78,
  "source": "Recorded dataset source",
  "matched_question": "What is ovulation?"
}
```

The endpoint returns HTTP 400 for invalid requests, missing or empty
messages, non-text messages, and messages longer than 500 characters.
Unexpected processing errors are logged and return a generic error
message.

## Evaluation and Limitations

The project evaluates several different aspects:

-   **Neural Network test accuracy:** how often the classifier predicts
    the expected category on the held-out test set.
-   **Retrieval category accuracy:** how often the retrieved question
    has the same category as the test question.
-   **Average similarity:** the retrieval similarity score; it is not a
    medical confidence score.
-   **Manual relevance review:** whether the selected answer actually
    answers the question.
-   **Source review:** whether the reference supports the answer.

A category mismatch does not always mean the answer is irrelevant. A
category match does not guarantee the answer is correct. Similarity
scores do not prove medical accuracy. The dataset is relatively small,
and the system may struggle with unfamiliar wording, overlapping topics,
or questions not represented in its examples.

## Responsible Use

-   HERFLOW AI provides general education, not diagnosis or treatment.
-   It is not a substitute for a qualified healthcare professional.
-   Do not rely on it to decide whether urgent symptoms can be ignored.
-   Seek professional assessment for severe pain, unusually heavy
    bleeding, fainting, or other worrying symptoms.
-   Review health content and references regularly.
-   Avoid collecting unnecessary personal or sensitive health
    information.

## Future Improvements

-   Expand and medically review the dataset using reliable references.
-   Improve coverage and reduce ambiguous or overlapping examples.
-   Use similarity-aware or grouped splitting to reduce near-duplicate
    leakage between training and test sets.
-   Evaluate retrieval with human relevance review, not category
    accuracy alone.
-   Integrate semantic retrieval into the live application only after
    testing it.
-   Improve uncertainty handling and automated tests.
-   Package the system as a Windows desktop application.
-   Explore an Android version after stabilizing the core system.

## Developer

**Developed by MYCOKHAN**

HERFLOW AI is an educational technology project demonstrating the
integration of machine learning, natural language processing, and web
development for menstrual-health education.

------------------------------------------------------------------------

*Review the dataset, model outputs, and referenced health information
before presenting HERFLOW AI as a source of health guidance.*
