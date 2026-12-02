import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import app as herflow_app


CASES_PATH = Path(__file__).with_name("bilingual_evaluation_cases.json")
SW_WORDS = {
    "baadhi", "baada", "bila", "damu", "daktari", "dalili", "hedhi",
    "hiyo", "huwa", "inaweza", "jinsi", "kabla", "kama", "kawaida",
    "kwa", "kwamba", "kwenye", "lakini", "maumivu", "mabadiliko",
    "mimba", "muda", "mzunguko", "na", "ndiyo", "ndio", "ni", "nini",
    "pedi", "pamoja", "siku", "tafuta", "tumbo", "ujauzito", "unaweza",
    "ushauri", "wa", "wakati", "wako", "wangu", "watu", "ya", "yangu",
    "yoyote", "za"
}
UNSUPPORTED_QUESTIONS = [
    "What is the capital city of France?",
    "Nani alianzisha mchezo wa soka?",
    "How do I repair a broken laptop screen?",
    "Mji mkuu wa Kenya ni upi?",
    "Je, timu ipi ilishinda mechi ya jana?",
    "Kamera ya simu inarekebishwaje?",
]
DASHBOARD_STARTER_QUESTIONS = [
    "Mzunguko wangu ukoje?",
    "Kwa nini hedhi inachelewa?",
    "Maumivu ya hedhi husababishwa na nini?",
    "Ninawezaje kufuatilia mzunguko wangu?"
]


def detect_answer_language(answer):
    tokens = set(re.findall(r"[a-z]+", str(answer).lower()))
    return "sw" if len(tokens & SW_WORDS) >= 3 else "en"


def evaluate(output_path=None):
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    counts = Counter(case["language"] for case in cases)
    if counts != Counter({"sw": 50, "en": 50, "mixed": 20}):
        raise AssertionError(f"Unexpected evaluation set distribution: {counts}")

    normalize = lambda text: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()
    training_questions = {normalize(question) for question in herflow_app.df["question"]}
    overlap = [case["question"] for case in cases if normalize(case["question"]) in training_questions]
    if overlap:
        raise AssertionError(f"Evaluation questions overlap training data ({len(overlap)} exact matches).")

    rows = []
    for case in cases:
        result = herflow_app.ask_herflow(case["question"])
        detected_language = herflow_app.detect_question_language(case["question"])
        rows.append({
            "question": case["question"],
            "expected_category": case["category"],
            "language": case["language"],
            "predicted_category": result.get("predicted_category"),
            "retrieved_category": result.get("category"),
            "answer_language": detect_answer_language(result.get("answer", "")),
            "declared_answer_language": result.get("answer_language"),
            "detected_question_language": detected_language,
            "success": bool(result.get("success")),
            "source_available": bool(result.get("source")),
            "source_is_url": bool(re.search(r"https?://", str(result.get("source", "")))),
            "similarity": result.get("similarity"),
            "matched_question": result.get("matched_question"),
            "retrieval_method": result.get("retrieval_method"),
        })

    def rate(predicate):
        return round(sum(predicate(row) for row in rows) / len(rows), 4)

    supported_metrics = {
        "intent_category_accuracy": rate(
            lambda row: row["predicted_category"] == row["expected_category"]
        ),
        "retrieved_category_accuracy_proxy": rate(
            lambda row: row["success"] and row["retrieved_category"] == row["expected_category"]
        ),
        "expected_response_language_match": rate(
            lambda row: row["declared_answer_language"] == ("en" if row["language"] == "en" else "sw")
        ),
        "lexical_response_language_match": rate(
            lambda row: row["answer_language"] == ("en" if row["language"] == "en" else "sw")
        ),
        "input_language_detection": rate(
            lambda row: row["detected_question_language"] == ("en" if row["language"] == "en" else "sw")
        ),
        "source_present": rate(lambda row: row["source_available"]),
        "source_url_present": rate(lambda row: row["source_is_url"]),
        "nonfallback_response_rate": rate(lambda row: row["retrieved_category"] != "Unknown"),
    }
    for metric in (
        "expected_response_language_match",
        "input_language_detection",
        "source_present",
        "nonfallback_response_rate",
    ):
        if supported_metrics[metric] != 1.0:
            raise AssertionError(
                f"Expected 100% {metric}; got {supported_metrics[metric]:.1%}."
            )
    retrieval_method_counts = dict(Counter(
        row["retrieval_method"] or "unknown" for row in rows
    ))

    unsupported = []
    for question in UNSUPPORTED_QUESTIONS:
        result = herflow_app.ask_herflow(question)
        unsupported.append({
            "question": question,
            "returned_unknown": result.get("category") == "Unknown",
            "source_available": bool(result.get("source")),
            "similarity": result.get("similarity"),
            "retrieval_method": result.get("retrieval_method"),
        })

    dashboard_starters = []
    for question in DASHBOARD_STARTER_QUESTIONS:
        result = herflow_app.ask_herflow(question)
        dashboard_starters.append({
            "question": question,
            "answered": result.get("category") != "Unknown",
            "answer_language": result.get("answer_language"),
            "source_available": bool(result.get("source")),
            "retrieval_method": result.get("retrieval_method"),
            "matched_question": result.get("matched_question"),
        })

    report = {
        "dataset_rows_loaded_by_app": int(len(herflow_app.df)),
        "evaluation_cases": len(cases),
        "case_counts": dict(counts),
        "metrics": supported_metrics,
        "retrieval_method_counts": retrieval_method_counts,
        "unsupported_case_count": len(unsupported),
        "unsupported_fallback_rate": round(
            sum(row["returned_unknown"] for row in unsupported) / len(unsupported), 4
        ),
        "unsupported_cases": unsupported,
        "dashboard_starter_questions": dashboard_starters,
        "dashboard_starters_passed": sum(
            row["answered"] and row["answer_language"] == "sw"
            and row["source_available"]
            for row in dashboard_starters
        ),
        "category_match_is_proxy_not_medical_answer_validation": True,
        "cases": rows,
    }

    if report["dashboard_starters_passed"] != len(DASHBOARD_STARTER_QUESTIONS):
        raise AssertionError("One or more dashboard starter questions failed.")
    if report["unsupported_fallback_rate"] != 1.0:
        raise AssertionError("One or more unsupported questions did not return Unknown.")

    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HERFLOW AI on fixed bilingual questions.")
    parser.add_argument("--output", help="Optional path for a detailed JSON result report.")
    arguments = parser.parse_args()
    evaluate(arguments.output)
