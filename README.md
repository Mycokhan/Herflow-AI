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
-   English and Kiswahili question handling, including mixed-language
    queries.
-   Hybrid TF-IDF and semantic retrieval of curated answers.
-   Display of the retrieved answer and its recorded source.
-   Relevance thresholds and an Unknown fallback for unsupported
    questions.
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

  Sentence Transformers               English semantic retrieval and
                                      evaluation

  HTML, CSS, JavaScript               User interface

  CSV                                 Dataset storage
  -----------------------------------------------------------------------

**Implementation note:** The live Flask app uses language-aware hybrid
retrieval: TF-IDF for Kiswahili and mixed-language questions, and Sentence
Transformers for English questions. Narrow, explicit topic hints can
constrain candidates for questions about PMS, late or irregular periods,
pregnancy tests, safe days, heavy bleeding, and tracking records. The
Neural Network remains the topic classifier; the model architecture has
not been replaced.

## Project Structure

``` text
Herflow_AI/
├── app.py
├── auth_bridge.py
├── train.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── herflow_master_dataset.csv
│   └── herflow_kiswahili_expansion.csv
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
├── static/
│   ├── script.js
│   └── style.css
├── templates/
│   └── index.html
├── test_auth_bridge.py
├── tests/
│   ├── bilingual_evaluation_cases.json
│   └── evaluate_bilingual.py
├── tools/
│   └── merge_bilingual_dataset.py
└── venv/
```

Training reports are generated locally. Model and dataset backups are
kept locally and excluded from version control; the Git history retains
the prior dataset version. The local `venv/` directory should not be
committed.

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
6.  The app detects the input language and selects TF-IDF for
    Kiswahili/mixed input or Sentence Transformers for English input.
7.  Explicit topic hints may narrow candidates to a directly relevant
    category; the neural category prediction is only a small ranking
    preference, not a medical assessment.
8.  The selected answer must meet its retrieval threshold. Otherwise,
    HERFLOW returns an Unknown fallback in the detected language.
9.  Flask returns the answer, source, answer language, retrieval method,
    similarity and matched question.
10. JavaScript displays the response in the chat interface.

### Classifier and retrieval are different

The Neural Network predicts a category. Retrieval uses a separate
language-aware index; the predicted category can influence ranking but
does not override language filtering or the retrieval thresholds.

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

### Bilingual retrieval

The trained TF-IDF vectorizer combines word-level features (unigrams and
bigrams) with character-level features. It serves Kiswahili and mixed
questions, where the semantic model has weaker Kiswahili coverage.
Ordinary TF-IDF matches use a `0.35` threshold. When an explicit topic
hint has filtered the candidate set, the current calibrated threshold is
`0.25`. The semantic path uses the existing `0.45` threshold. These
scores are retrieval measures, not confidence estimates or medical
accuracy scores.

### Semantic retrieval

`sentence-transformers/all-MiniLM-L6-v2` serves English questions and is
also evaluated during training. Every language route retains the
Unknown fallback. Topic filtering is intentionally limited to explicit
keywords and should be expanded only after evaluation.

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
  `language`   Answer language: `en` or `sw`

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

### Current dataset inventory

The master contains **507 records**: 407 preserved English records and
100 Kiswahili records (10 new examples in each of the ten categories).
The original records' question, answer, category and source fields were
preserved; their language is labeled `en`. The Kiswahili expansion is
stored in `dataset/herflow_kiswahili_expansion.csv`; its repeatable,
duplicate-safe merge is implemented in
`tools/merge_bilingual_dataset.py`. The original dataset backup is kept
locally and is not included in the repository; the prior version remains
available in Git history.

| Category | Records |
|---|---:|
| `menstruation` | 49 |
| `menstrual_cycle` | 54 |
| `cycle_phases` | 47 |
| `ovulation` | 53 |
| `fertility` | 49 |
| `menstrual_symptoms` | 53 |
| `pms` | 51 |
| `menstrual_hygiene` | 51 |
| `menstrual_disorders` | 49 |
| `menstrual_health` | 51 |

New examples cite verified public health references from WHO, NHS, and
the U.S. Office on Women's Health. Existing English source fields were
not rewritten. References support educational content but do not replace
clinical review.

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

Before running the application, confirm that these files exist in
`model/`:

-   `herflow_best.keras`
-   `vectorizer.pkl`
-   `label_encoder.pkl`
-   `retrieval_vectorizer.pkl`
-   `retrieval_data.csv`
-   `semantic_embeddings.npy`
-   `semantic_config.json`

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

The server binds to `127.0.0.1` by default. Keep this setting when using
the authenticated HERFLOW integration. For standalone LAN testing only,
set `HERFLOW_AI_HOST=0.0.0.0` and use the computer's current local IP
address on the other device. Flask's development server should not be
exposed directly to the public internet.

## Integrate with the main HERFLOW application

The main PHP application embeds the existing interface at `/embed`; the
standalone `/` page and its AI behavior remain available. The integration
uses a short-lived HMAC-signed ticket from the authenticated PHP session.
The Flask page requests a fresh ticket from the parent for each embedded
chat request. PHP session cookies and menstrual-cycle records are not sent
to Flask. Embedded conversation history is not persisted in browser
storage.

Set these environment variables before starting the Flask service:

```powershell
$env:HERFLOW_AI_HOST = "127.0.0.1"
$env:HERFLOW_MAIN_ORIGIN = "http://localhost:8000"
$env:HERFLOW_AI_BRIDGE_SECRET = "<same randomly generated secret as the PHP app>"
python app.py
```

Configure `HERFLOW_AI_BRIDGE_SECRET` to the same securely generated value
in the PHP server environment. It must contain at least 32 characters and
must not be committed to source control. `HERFLOW_MAIN_ORIGIN` must exactly
match the origin used in the browser, including scheme and port; for
example, `http://127.0.0.1:8000` is distinct from
`http://localhost:8000`.

The embedded response permits framing only from the configured main
origin. The standalone page sends `X-Frame-Options: DENY` and a restrictive
`frame-ancestors` policy. A small `/health` endpoint supports the PHP
page's bounded availability check. The local development server binds to
loopback by default; changing it to `0.0.0.0` exposes the service to other
network interfaces and should be done only for controlled LAN testing.

Run the dependency-free bridge tests with:

```powershell
python -m unittest test_auth_bridge -v
```

## Train the AI

From the project root and with the virtual environment active:

``` bash
python train.py
```

The repeatable dataset merge and validation commands are:

```powershell
python tools/merge_bilingual_dataset.py --check
python tools/merge_bilingual_dataset.py
```

After a meaningful dataset change, back up `model/`, run the merge
validation, then run `python train.py`. Training preserves the existing
Neural Network architecture, evaluates TF-IDF and semantic retrieval,
rebuilds the retrieval indexes, and saves model artifacts and reports in
`model/`.

Run the fixed bilingual evaluation after training or retrieval changes:

```powershell
python tests/evaluate_bilingual.py
```

The evaluation runner checks for exact normalized overlap between the
120 held-out questions and the training questions. It also checks the
four HERFLOW dashboard starter prompts and six unsupported questions.
Pass `--output <path-outside-the-project>` if you need the full case-level
JSON report.

Before replacing production model files:

1.  Back up the current `model/` folder.
2.  Review the training summary and error reports.
3.  Test questions from all ten categories.
4.  Manually check whether retrieved answers address the questions.
5.  Verify the health references and answer wording.
6.  Test how the system handles unrelated or unclear questions.
7.  Restart the Flask service so it loads the rebuilt artifacts.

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
  "matched_question": "What is ovulation?",
  "answer_language": "en",
  "retrieval_method": "semantic"
}
```

The endpoint returns HTTP 400 for invalid requests, missing or empty
messages, non-text messages, and messages longer than 500 characters.
Unexpected processing errors are logged and return a generic error
message.

## Evaluation and Limitations

The fixed, held-out evaluation has 50 Kiswahili, 50 English and 20
mixed-language questions. On the same 120 questions:

| Metric | Before expansion | Expanded bilingual system |
|---|---:|---:|
| Neural category accuracy | 56.7% | 70.8% |
| Retrieved-category match (relevance proxy) | 42.5% | 90.8% |
| Expected response-language match | 41.7% | 100% |
| Input-language detection | 91.7% | 100% |
| Source present | 60.8% | 100% |
| Source URL present | 25.0% | 80.8% |
| Non-fallback response rate on supported questions | 60.8% | 100% |

The expanded build returned Kiswahili answers with source metadata for
all four dashboard starter prompts. It returned Unknown for all six
unsupported test questions (the baseline returned Unknown for 3/3
unsupported questions; the unsupported sample sizes differ). These are
local evaluation results, not medical validation.

The training script's separate held-out split reported 70.13% Neural
Network accuracy, 46.75% TF-IDF category accuracy, and 62.34% semantic
category accuracy. These figures are not directly comparable with the
fixed bilingual evaluation because the splits and measurements differ.

**Important limitations:** retrieved-category match is only a proxy;
category mismatch does not always mean an answer is irrelevant, and a
match does not prove correctness. Manual review found some answers that
are related but do not fully answer the exact question, particularly
where categories overlap. Similarity scores are not confidence scores.
The dataset is still relatively small and requires medical review.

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
-   Continue human review of retrieved answers and citations, especially
    for overlapping or uncommon questions.
-   Expand semantic evaluation and bilingual paraphrase coverage without
    leaking held-out questions into training.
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
