"""Read-only apostrophe sensitivity check on the two frozen prediction runs."""
import argparse
import collections
import json
from pathlib import Path

from cloud.d2000_evaluation import score, temperature
from experiments import core


def rescore(baseline_receipt, paired_receipt):
    legacy = score.read(baseline_receipt)
    # score.inputs locates this receipt and its adjacent matched_eval tree.
    score.INPUT = baseline_receipt.parent
    receipt, _, gold, contexts, tasks, t05 = temperature.inputs(legacy)
    paired = score.read(paired_receipt)
    predictions = paired_receipt.with_name(temperature.CHECKPOINT.name)
    score.require(
        paired["status"] == "complete" and paired["completed"] == len(tasks)
        and paired["checkpoint_sha256"] == score.sha(predictions),
        "complete frozen temperature predictions")
    provenance = paired["provenance"]
    score.require(
        provenance["temperature"] == 0.8 and provenance["seed"] == 0
        and provenance["base_model"] == temperature.MODEL
        and provenance["adapter_sha256"] == temperature.infer.D2000_ADAPTER
        and provenance["baseline_prediction_sha256"]
        == receipt["group_receipts"]["d2000"]["prediction_sha256"]
        and provenance["frozen_hashes"] == receipt["frozen_hashes"],
        "paired run provenance")
    t08 = core.unique(core.rows(predictions), "qid")
    score.require(set(t05) == set(t08) == set(tasks), "same 76 question IDs")

    t05_expected = temperature.BASE_EXPECTED
    t08_expected = {
        row["metric"]: (row["t08_numerator"], row["t08_denominator"])
        for row in paired["metrics"]}
    result, revised_states = {}, {}
    for label, rows, expected in (("t05", t05, t05_expected), ("t08", t08, t08_expected)):
        original, old, _ = temperature.metrics(rows, gold, contexts)
        score.require(original == expected, f"{label} historical metric reproduction")
        revised, new, _ = temperature.metrics(rows, gold, contexts, normalize_apostrophes=True)
        score.require(original["citations"] == revised["citations"], f"{label} unchanged citations")
        revised_states[label] = new
        result[label] = {
            "historical": original,
            "normalized": revised,
            "changed": [
                {"question_id": qid, "answerable": gold[qid]["answerable"],
                 "from": old[qid], "to": new[qid]}
                for qid in sorted(tasks) if old[qid] != new[qid]],
        }
    result["normalized_paired_transitions"] = {
        name: dict(sorted(collections.Counter(
            revised_states["t05"][qid] + "_to_" + revised_states["t08"][qid]
            for qid in tasks if gold[qid]["answerable"] == answerable).items()))
        for name, answerable in (("answerable", True), ("unanswerable", False))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_receipt", type=Path)
    parser.add_argument("paired_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(rescore(args.baseline_receipt, args.paired_receipt), indent=2))


if __name__ == "__main__":
    main()
