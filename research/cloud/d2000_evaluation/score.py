"""Apply the published D1000 metric definitions to matched private responses."""
import collections
import csv
import json
from pathlib import Path

from cloud.d2000_evaluation.infer import EVALUATION, GROUPS, INPUT, WORK, require, sha, read
from experiments import core

RECEIPT = WORK / "d2000_matched_evaluation_receipt.json"
MATRIX = (("base", "base"), ("base", "base-rag"), ("d1000", "sft"),
          ("d1000", "sft-rag"), ("d2000", "sft"), ("d2000", "sft-rag"))


def metric(row, name, numerator, denominator):
    row[name + "_numerator"] = numerator
    row[name + "_denominator"] = denominator
    row[name] = numerator / denominator if denominator else None


def inputs():
    [receipt_path] = list(INPUT.rglob("d2000_matched_inference_receipt.json"))
    receipt = read(receipt_path)
    require(receipt["status"] == "inference_complete" and receipt["predictions"] == 456, "inference coverage")
    root = receipt_path.parent / "matched_eval"
    for name, expected in EVALUATION.items():
        require(sha(root / "evaluation" / name) == expected, "frozen evidence")
    gold = {g["id"]: g for g in core.rows(root / "evaluation/gold.jsonl")}
    contexts = {r["qid"]: r for r in core.rows(root / "evaluation/contexts.jsonl")}
    response = {}
    for group in GROUPS:
        path = root / "predictions" / group / "responses.jsonl"
        require(sha(path) == receipt["group_receipts"][group]["prediction_sha256"], "prediction pin")
        for row in core.rows(path):
            key = (group, row["condition"], row["qid"])
            require(key not in response and key[:2] in MATRIX and key[2] in gold, "response key")
            response[key] = row
    require(len(response) == 456 and len(gold) == 76 and sum(g["answerable"] for g in gold.values()) == 67,
            "frozen populations")
    return receipt, root, gold, contexts, response


def task_index(root, response):
    from cloud.d1000 import judging
    import shutil
    import tempfile
    staging = tempfile.TemporaryDirectory(prefix="d2000_matched_packets_")
    stage = Path(staging.name)
    index = {}
    for group in GROUPS:
        path = stage / group
        path.mkdir()
        (path / "evaluation").symlink_to(root / "evaluation", target_is_directory=True)
        runs = path / "runs" / "ministral3b"
        runs.mkdir(parents=True)
        shutil.copy2(root / "predictions" / group / "responses.jsonl", runs / "matched-responses.jsonl")
        for task, meta in judging.tasks(path):
            key = (group, meta["condition"], meta["qid"])
            require(key in response and key not in index, "historical judge packet keys")
            # Original key omitted the adapter and decoding. Bind the new key to
            # this exact group and judge input, without exposing group to the judge.
            task["evaluation_id"] = core.digest({"group": group, "protocol": "matched-sampling-t05-v1",
                                                 "packet": task})[:24]
            index[key] = task
    staging.cleanup()
    require(len({row["evaluation_id"] for row in index.values()}) == len(index), "opaque judge identities")
    return index


def summarise(receipt, gold, contexts, response, tasks, votes=None):
    from cloud.single_judge_fast.reporting import mean_parts
    ab = core.load_module("_matched_d1000_abstention", "eval/abstention.py")
    votes = votes or {}
    require(set(votes).issubset({task["evaluation_id"] for task in tasks.values()}), "vote population")
    answers = {}
    results = []
    for group, condition in MATRIX:
        row = {"group": group, "condition": condition, "benchmark_questions": 76}
        n = collections.Counter()
        correct = []
        cite = []
        rag = condition.endswith("-rag")
        for qid, g in gold.items():
            key = (group, condition, qid)
            record = response[key]
            answer = record["answer"]
            refused = ab.is_abstention_assertion(answer, abstain_sentence=core.common.ABSTAIN_SENTENCE,
                                                citation_re=core.common.CITATION_RE)
            check = core.rag.verify_citations(answer, contexts[qid]["chunks"])
            n["parse"] += int(refused or check["n_total"] > 0)
            n["false_refusal" if g["answerable"] else "correct_refusal"] += int(refused)
            content = core.common.CITATION_RE.sub("", answer)
            has_answer = record["final_answer_present"] and any(char.isalnum() for char in content)
            n["no_usable_final_answer"] += int(not has_answer)
            n["hit_token_cap"] += int(record["output_tokens"] >= 700)
            answers[key] = "refusal" if refused else "answer" if has_answer else "missing"
            if rag:
                n["resolved"] += check["n_supported"]
                n["citations"] += check["n_total"]
            task = tasks.get(key)
            if task is None:
                n["excluded_by_original_blinding_check"] += 1
                continue
            vote = votes.get(task["evaluation_id"])
            if vote is not None:
                n["judged"] += 1
                correct.append(vote["correctness"])
                if rag:
                    cite.extend(item["support"] for item in vote["citation_assessments"])
        for name, num, den in (("parse_rate", n["parse"], 76), ("false_refusal", n["false_refusal"], 67),
                               ("correct_refusal", n["correct_refusal"], 9),
                               ("citation_resolution", n["resolved"] if rag else None,
                                n["citations"] if rag else None)):
            metric(row, name, num, den)
        for name, values in (("answer_correctness", correct), ("citation_support", cite)):
            _, num, den = mean_parts(values)
            metric(row, name, num if den else None, den if name != "citation_support" or rag else None)
        for key in ("no_usable_final_answer", "hit_token_cap", "judged", "excluded_by_original_blinding_check"):
            row[key] = n[key]
        row["unscored_correctness"] = 76 - row["answer_correctness_denominator"]
        results.append(row)
    paired = []
    for condition in ("sft", "sft-rag"):
        pairs = collections.Counter((answers["d1000", condition, q], answers["d2000", condition, q])
                                    for q, g in gold.items() if g["answerable"])
        require(sum(pairs.values()) == 67, "paired answerable denominator")
        paired.append({"condition": condition, "answerable": 67,
                       "d1000_answer_d2000_refusal": pairs["answer", "refusal"],
                       "d1000_refusal_d2000_answer": pairs["refusal", "answer"],
                       "both_refused": pairs["refusal", "refusal"], "both_answered": pairs["answer", "answer"],
                       "at_least_one_missing_final": sum(n for states, n in pairs.items() if "missing" in states)})
    require(sum(r["judged"] for r in results) == len(votes), "semantic vote reconciliation")
    for name, table in (("matched_results.csv", results), ("paired_refusals.csv", paired)):
        with (WORK / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return {
        "status": "scored" if len(votes) == len(tasks) else "semantic_scores_incomplete",
        "inference": receipt,
        "reference_population": {"total": 76, "answerable": 67, "unanswerable": 9},
        "semantic_scoring": {"votes": len(votes), "historical_rubric_eligible": len(tasks),
                             "excluded_by_original_blinding_check": 456 - len(tasks),
                             "denominator": "non-null rubric scores; 0, 0.5 or 1",
                             "citation_support_denominator": "non-null scored citation occurrences"},
        "parse_rule": "recognized D1000 refusal or at least one parseable citation",
        "malformed_treatment": "All predictions remain in refusal and parse denominators. Missing final answers "
                               "are separate from substantive answers for paired transitions. Responses at the "
                               "token cap carry output_complete=false in the historical semantic rubric.",
        "results": results, "paired_refusals": paired,
    }


def run():
    receipt, root, gold, contexts, response = inputs()
    tasks = task_index(root, response)
    core.write_json(RECEIPT, summarise(receipt, gold, contexts, response, tasks))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        RECEIPT.write_text(json.dumps({"status": "failed", "type": type(error).__name__,
                                      "trace": [f"{Path(f.filename).name}:{f.lineno}"
                                                for f in traceback.extract_tb(error.__traceback__)]}))
        raise SystemExit(1) from None
