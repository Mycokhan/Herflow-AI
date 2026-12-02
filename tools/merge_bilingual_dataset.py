import argparse
import csv
import re
import shutil
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MASTER_DEFAULT = ROOT / "dataset" / "herflow_master_dataset.csv"
EXPANSION_DEFAULT = ROOT / "dataset" / "herflow_kiswahili_expansion.csv"
BACKUP_DEFAULT = ROOT / "dataset" / "backups" / "herflow_master_dataset_pre_bilingual.csv"
FIELDS = ["question", "answer", "category", "source", "language"]
REQUIRED_FIELDS = FIELDS[:4]


def normalize_question(question):
    normalized = re.sub(r"[^a-z0-9\s]", " ", question.casefold())
    return re.sub(r"\s+", " ", normalized).strip()


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row.")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        rows = []
        for row in reader:
            if not any((value or "").strip() for value in row.values()):
                continue
            rows.append({
                field: (row.get(field) or "").strip()
                for field in reader.fieldnames
            })
        return rows, reader.fieldnames


def merge(master_path, expansion_path, backup_path, check_only=False):
    existing, master_fields = read_rows(master_path)
    expansion, expansion_fields = read_rows(expansion_path)
    if "language" not in expansion_fields:
        raise ValueError("The expansion dataset must include a language column.")

    for row in existing:
        row.setdefault("language", "en")
        if not row["language"]:
            row["language"] = "en"
        row["language"] = row["language"].lower()
        if row["language"] not in {"en", "sw"}:
            raise ValueError(f"Unsupported language value in the master dataset: {row['language']}")

    seen = {}
    for row in existing:
        for field in REQUIRED_FIELDS:
            if not row.get(field):
                raise ValueError(f"The master dataset contains an empty {field} value.")
        key = normalize_question(row["question"])
        if not key:
            raise ValueError("The master dataset contains an empty normalized question.")
        if key in seen:
            raise ValueError("The master dataset contains duplicate normalized questions.")
        seen[key] = row

    additions = []
    for row in expansion:
        for field in FIELDS:
            if not row.get(field):
                raise ValueError(f"The expansion dataset contains an empty {field} value.")
        row["language"] = row["language"].lower()
        if row["language"] != "sw":
            raise ValueError("Every added example must be marked with language 'sw'.")
        key = normalize_question(row["question"])
        if key in seen:
            previous = seen[key]
            if any(previous.get(field, "") != row[field] for field in FIELDS):
                raise ValueError(f"Conflicting duplicate question in expansion data: {row['question']}")
            continue
        seen[key] = row
        additions.append({field: row[field] for field in FIELDS})

    print(f"Existing records: {len(existing)}")
    print(f"Expansion records: {len(expansion)}")
    print(f"New records to add: {len(additions)}")
    print(f"Final record count: {len(existing) + len(additions)}")

    if check_only:
        return

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if not backup_path.exists():
        shutil.copy2(master_path, backup_path)

    master_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8-sig",
        newline="",
        dir=master_path.parent,
        delete=False,
    ) as temporary:
        temp_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS} for row in existing)
        writer.writerows(additions)
        temporary.flush()

    temp_path.replace(master_path)
    print(f"Backup created or preserved: {backup_path}")
    print(f"Updated master dataset: {master_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Safely merge bilingual records into the HERFLOW master dataset.")
    parser.add_argument("--master", type=Path, default=MASTER_DEFAULT)
    parser.add_argument("--expansion", type=Path, default=EXPANSION_DEFAULT)
    parser.add_argument("--backup", type=Path, default=BACKUP_DEFAULT)
    parser.add_argument("--check", action="store_true", help="Validate and preview counts without writing files.")
    args = parser.parse_args()
    merge(args.master, args.expansion, args.backup, check_only=args.check)
