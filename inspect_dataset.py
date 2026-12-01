
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/menstrual_health.csv")

print("\n================================")
print("HERFLOW AI DATASET INSPECTION")
print("================================")

# Total records
print("\nTotal questions:", len(df))

# Number of categories
print("Total categories:", df["category"].nunique())

# Questions per category
print("\nQuestions per category:")
print(df["category"].value_counts())

# Unique questions
print("\nUnique questions:", df["question"].nunique())

# Unique answers
print("Unique answers:", df["answer"].nunique())

# Unique answers in each category
print("\nUnique answers per category:")

for category in sorted(df["category"].unique()):

    category_data = df[df["category"] == category]

    unique_answers = category_data["answer"].nunique()

    print(f"{category}: {unique_answers} unique answer(s)")

# Duplicate questions
duplicates = df[df["question"].duplicated()]

print("\nDuplicate questions:", len(duplicates))

print("\n================================")
print("DATASET INSPECTION COMPLETED")
print("================================")
