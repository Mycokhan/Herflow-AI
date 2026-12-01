import pandas as pd
import re
from pathlib import Path

# ==========================================
# 1. LOAD ALL DATASETS
# ==========================================

dataset_files = [
    "dataset/herflow_curated_dataset_50.csv",
    "dataset/herflow_dataset_batch2_100.csv",
    "dataset/herflow_dataset_batch3_150.csv",
    "dataset/herflow_dataset_batch4_100.csv"
]

datasets = []

required_columns = ["question", "answer", "category", "source"]

for file_path in dataset_files:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    dataset = pd.read_csv(path)

    # Check required columns
    missing_columns = [
        column for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path} is missing columns: {missing_columns}"
        )

    datasets.append(dataset[required_columns])

    print(
        f"Loaded: {file_path} | "
        f"Rows: {len(dataset)}"
    )


print("\nAll four datasets loaded successfully!")


# ==========================================
# 2. COMBINE DATASETS
# ==========================================

combined = pd.concat(
    datasets,
    ignore_index=True
)

print("\nBefore removing duplicates:")
print("Total questions:", len(combined))


# ==========================================
# 3. NORMALIZE QUESTIONS
# ==========================================

def normalize_question(question):

    question = str(question).lower().strip()

    question = re.sub(
        r"[^a-z0-9\s]",
        " ",
        question
    )

    question = re.sub(
        r"\s+",
        " ",
        question
    )

    return question.strip()


combined["normalized_question"] = (
    combined["question"].apply(normalize_question)
)


# ==========================================
# 4. REMOVE DUPLICATE QUESTIONS
# ==========================================

before_removal = len(combined)

combined = combined.drop_duplicates(
    subset=["normalized_question"],
    keep="first"
)

after_removal = len(combined)

duplicates_removed = before_removal - after_removal

combined = combined.drop(
    columns=["normalized_question"]
)


# ==========================================
# 5. CHECK DATA QUALITY
# ==========================================

print("\nDATASET QUALITY CHECK")
print("---------------------")

print("Missing values:")
print(combined.isnull().sum())

print("\nDuplicate questions remaining:")

print(
    combined["question"].apply(
        normalize_question
    ).duplicated().sum()
)


# ==========================================
# 6. SAVE MASTER DATASET
# ==========================================

output_path = "dataset/herflow_master_dataset.csv"

combined.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 7. DISPLAY FINAL RESULTS
# ==========================================

print("\n==========================================")
print(" MASTER DATASET CREATED SUCCESSFULLY!")
print("==========================================")

print("Total questions before cleaning:", before_removal)

print("Duplicates removed:", duplicates_removed)

print("Total unique questions:", len(combined))

print("Unique answers:", combined["answer"].nunique())

print("Total categories:", combined["category"].nunique())

print("\nCategory distribution:")

print(
    combined["category"].value_counts().sort_index()
)

print("\nMissing values:")

print(combined.isnull().sum())

print("\nSaved to:", output_path)

print("\nHERFLOW AI DATASET UPDATE COMPLETED!")