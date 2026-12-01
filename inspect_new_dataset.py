import pandas as pd

# Load curated dataset
df = pd.read_csv("dataset/herflow_curated_dataset_50.csv")

print("=" * 50)
print("HERFLOW AI - DATASET INSPECTION")
print("=" * 50)

print("\nTotal questions:", len(df))
print("Unique questions:", df["question"].nunique())
print("Unique answers:", df["answer"].nunique())
print("Total categories:", df["category"].nunique())

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nUnique answers per category:")
print(df.groupby("category")["answer"].nunique())

print("\nSample questions and answers:")

for index, row in df.head(10).iterrows():
    print(f"\nQuestion {index + 1}: {row['question']}")
    print(f"Answer: {row['answer']}")
    print(f"Category: {row['category']}")