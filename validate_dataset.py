import pandas as pd
import re

# Load master dataset
file_path = "dataset/herflow_master_dataset.csv"
df = pd.read_csv(file_path)

print("=" * 50)
print("       HERFLOW AI - DATASET QUALITY REPORT")
print("=" * 50)

# 1. Basic information
print("\n1. DATASET INFORMATION")
print("-" * 30)
print("Total questions:", len(df))
print("Unique questions:", df["question"].nunique())
print("Unique answers:", df["answer"].nunique())
print("Categories:", df["category"].nunique())

# 2. Missing values
print("\n2. MISSING VALUES")
print("-" * 30)
print(df.isnull().sum())

# 3. Duplicate questions
print("\n3. DUPLICATE QUESTIONS")
print("-" * 30)

def normalize_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

normalized = df["question"].apply(normalize_text)

print("Duplicate questions:", normalized.duplicated().sum())

# 4. Category distribution
print("\n4. CATEGORY DISTRIBUTION")
print("-" * 30)
print(df["category"].value_counts())

# 5. Question length
print("\n5. QUESTION LENGTH")
print("-" * 30)

df["question_length"] = df["question"].astype(str).str.split().str.len()

print("Shortest question:", df["question_length"].min(), "words")
print("Longest question:", df["question_length"].max(), "words")
print("Average question length:", round(df["question_length"].mean(), 2), "words")

# Find very short questions
short_questions = df[df["question_length"] < 4]

print("\nQuestions with fewer than 4 words:")
print(len(short_questions))

# 6. Answer length
print("\n6. ANSWER LENGTH")
print("-" * 30)

df["answer_length"] = df["answer"].astype(str).str.split().str.len()

print("Shortest answer:", df["answer_length"].min(), "words")
print("Longest answer:", df["answer_length"].max(), "words")
print("Average answer length:", round(df["answer_length"].mean(), 2), "words")

# 7. Source information
print("\n7. SOURCE INFORMATION")
print("-" * 30)
print("Unique sources:", df["source"].nunique())
print("Missing sources:", df["source"].isnull().sum())

# 8. Final report
print("\n8. FINAL STATUS")
print("-" * 30)

if (
    df.isnull().sum().sum() == 0
    and normalized.duplicated().sum() == 0
):
    print("PASS: Basic dataset checks completed successfully.")
else:
    print("WARNING: Some dataset issues were detected.")

print("\nNOTE: Automated checks cannot confirm medical accuracy.")
print("Medical answers and their sources still require manual review.")

print("\nHERFLOW AI DATASET ASSESSMENT COMPLETED!")
print("=" * 50)