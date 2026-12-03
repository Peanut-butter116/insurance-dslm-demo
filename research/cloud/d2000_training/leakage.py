"""Repeat D1000's protected-question similarity gate on the pinned D2000 source."""
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

INPUT = Path("/kaggle/input")
RECEIPT = Path("/kaggle/working/d2000_leakage_receipt.json")
SOURCE_SHA = "46064f549c6aae672a3c29d8c9a70833f02c0cf2cf4484e701339d10292f6ffe"
GOLD_SHA = "233befbf343d93fcef52aa6983e7c34508d531ca203ae9efcd0a7b3ede678234"


def normalized(question):
    return " ".join(question.casefold().split())


def read(path_name, expected):
    [path] = [path for path in INPUT.rglob(path_name)
              if hashlib.sha256(path.read_bytes()).hexdigest() == expected]
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run():
    source = read("uk_motor_qa_d1988.jsonl", SOURCE_SHA)
    gold = read("gold_v2.jsonl", GOLD_SHA)
    protected = [normalized(row["question"]) for row in gold if row["split"] in ("test", "dev")]
    exact = near = 0
    for row in source:
        question = normalized(row["question"])
        if question in protected:
            exact += 1
        else:
            for comparator in protected:
                match = SequenceMatcher(None, question, comparator)
                if match.quick_ratio() >= 0.85 and match.ratio() >= 0.85:
                    near += 1
                    break
    result = dict(status="passed" if not exact and not near else "overlap_detected",
                  source_rows=len(source), protected_questions=len(protected), exact_rows=exact,
                  near_rows=near, method="normalized character SequenceMatcher >=0.85")
    RECEIPT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        RECEIPT.write_text(json.dumps(dict(status="failed", error=type(error).__name__)) + "\n")
        raise SystemExit(1) from None
