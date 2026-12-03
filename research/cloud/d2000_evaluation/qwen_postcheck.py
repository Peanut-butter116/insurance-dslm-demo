"""Offline post-generation check on the already-saved D2000 temperature pairs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
from time import monotonic

from cloud.d2000_evaluation import evidence_grade as grader
from cloud.d2000_evaluation import jev_postcheck as audit
from offline_classifier_smoke import (DEFAULT_MODEL, MODEL_FILES, MODEL_INPUT, WEIGHT_BYTES,
                                      compatible_host, inspect_packages)
from scripts.run_semantic_judge import reference_package
from topic_closed_choice import ClosedJudge, FAIL, render, verify_answer_position

WORK = grader.WORK
ROOT = grader.t.score.INPUT
PROMPT = Path(__file__).resolve().parents[2] / "QWEN_POSTCHECK_PROMPT.md"
RUN = "d2000-qwen-postcheck/1"
MAPPING = {"A": "SHOW", "B": "REFUSE"}
RECEIPT = WORK / "qwen_postcheck_receipt.json"
CHECKPOINT = "qwen_decisions.jsonl"
BATCH_SIZE = 4
PADDED_TOKEN_BUDGET = 8192


def require(condition, description):
    grader.t.score.require(condition, description)


def model_mount():
    path = ROOT / "models" / MODEL_INPUT
    if not path.is_dir():
        path = DEFAULT_MODEL
    require(all((path / name).is_file() for name in MODEL_FILES) and
            (path / "model.safetensors").stat().st_size == WEIGHT_BYTES, "pinned Qwen mount")
    return path


def prepare(gold, contexts, baseline, states, prompt):
    from transformers import AutoTokenizer

    model_path = model_mount()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                              use_fast=True)
    context_limit = json.loads((model_path / "config.json").read_text())["max_position_embeddings"]
    payloads, decisions, lengths = {}, {}, {}
    representations = []
    for qid, status in states.items():
        if status == "refusal":
            decisions[qid] = {"decision": "baseline_refusal"}
            continue
        question, answer = gold[qid]["question"], baseline[qid]["answer"]
        retrieved = contexts[qid]["chunks"]
        if not question.strip() or not answer.strip() or not retrieved or any(not c["text"].strip() for c in retrieved):
            decisions[qid] = {"decision": "input_failure", "reason": "missing_question_answer_or_passage"}
            continue
        # JSON is a data envelope. The policy extracts are the exact prompt text in original order.
        data = {"question": question, "saved_answer": answer,
                "retrieved_passages": grader.core.rag.format_context(retrieved)}
        packet = json.dumps(data, ensure_ascii=False)
        rendered = render(tokenizer, prompt, packet)
        length = len(tokenizer.encode(rendered, add_special_tokens=False))
        lengths[qid] = length
        if length + 1 > context_limit:
            decisions[qid] = {"decision": "input_failure", "reason": "context_budget_exceeded",
                              "prompt_tokens": length}
            continue
        representations.append(verify_answer_position(tokenizer, rendered, tuple(MAPPING)))
        payloads[qid] = packet
    require(bool(representations) and all(item == representations[0] for item in representations),
            "same two distinct single-token candidates at every submitted assistant boundary")
    return payloads, decisions, lengths, context_limit, representations[0]


def load_checkpoint(identity):
    candidates = list(ROOT.rglob(CHECKPOINT))
    if not candidates:
        return {}
    require(len(candidates) == 1, "one private checkpoint")
    [source] = candidates
    require(json.loads(source.with_name("qwen_checkpoint_identity.json").read_text()) == identity,
            "resume pins")
    rows = grader.core.rows(source)
    saved = {row["qid"]: row for row in rows}
    require(len(saved) == len(rows) and all(row["decision"] in
            ("SHOW", "REFUSE", "baseline_refusal", "input_failure", "inference_failure")
            for row in rows), "valid unique checkpoint decisions")
    return saved


def classify(judge, valid_ids, lengths, saved, append):
    indexes = sorted((i for i, qid in enumerate(valid_ids) if qid not in saved),
                     key=lambda i: (lengths[valid_ids[i]], valid_ids[i]))
    batches = []
    batch = []
    for i in indexes:
        if batch and (len(batch) == BATCH_SIZE or lengths[valid_ids[i]] * (len(batch) + 1) > PADDED_TOKEN_BUDGET):
            batches.append(batch)
            batch = []
        batch.append(i)
    if batch:
        batches.append(batch)
    for batch in batches:
        try:
            labels = judge.score(batch)
        except RuntimeError:
            labels = [FAIL] * len(batch)
        for index, label in zip(batch, labels, strict=True):
            if label == FAIL:
                try:
                    [label] = judge.score([index])
                except RuntimeError:
                    label = FAIL
            qid = valid_ids[index]
            append(qid, decision="inference_failure" if label == FAIL else label,
                   prompt_tokens=lengths[qid])
        if len(saved) // 5 != (len(saved) - len(batch)) // 5 or len(saved) == 76:
            print(json.dumps({"decisions_saved": len(saved), "expected": 76}), flush=True)


def aggregate(decisions, ledger, gold, states):
    rows = []
    for qid, saved in sorted(decisions.items()):
        old = ledger[qid]
        able = gold[qid]["answerable"]
        grade, support = old["t05_correctness"], old["t05_support"]
        substantive = states[qid] == "answer"
        group = audit.error_group(grade, support) if substantive else "baseline_refusal"
        usable = able and substantive and grade == "fully_correct" and support == "fully_supported"
        rows.append({"question_id": qid, "answerable": able, "baseline_outcome": states[qid],
                     "correctness": grade, "retrieval_support": support, "error_group": group,
                     "usable": usable, "decision": saved["decision"], "prompt_tokens": saved.get("prompt_tokens", ""),
                     "technical_reason": saved.get("reason", ""),
                     "existing_sijia_queue": old["existing_sijia_queue"] == "True"})
    conditions = {key: Counter(row["decision"] for row in rows if row["error_group"] == key)
                  for key in audit.KNOWN_ERROR}
    known = sum(conditions.values(), Counter())
    usable = Counter(row["decision"] for row in rows if row["usable"])
    outside = [r for r in rows if r["baseline_outcome"] == "answer" and
               r["error_group"] not in audit.KNOWN_ERROR and not r["usable"]]
    outside_groups = {}
    for row in outside:
        key = row["correctness"] + " / " + row["retrieval_support"]
        outside_groups.setdefault(key, Counter())[row["decision"]] += 1
    totals = Counter(row["decision"] for row in rows)
    require([sum(conditions[k].values()) for k in audit.KNOWN_ERROR] == [9, 4, 5] and
            (sum(usable.values()), len(outside), totals["baseline_refusal"]) == (37, 8, 13), "audit groups")
    metrics = {}
    for arm, visible in (("baseline", {"SHOW", "REFUSE", "input_failure", "inference_failure"}),
                         ("after", {"SHOW"})):
        delivered = [r for r in rows if r["decision"] in visible]
        refused = [r for r in rows if r["decision"] in ({"baseline_refusal"} if arm == "baseline" else
                                                        {"baseline_refusal", "REFUSE"})]
        metrics[arm] = {
            "fully_correct": sum(r["answerable"] and r["correctness"] == "fully_correct" for r in delivered),
            "fully_correct_supported": sum(r["usable"] for r in delivered),
            "unsupported_unanswerable": sum(not r["answerable"] and
                r["error_group"] in ("unsupported_only", "both") for r in delivered),
            "false_refusals": sum(r["answerable"] for r in refused),
            "correct_refusals": sum(not r["answerable"] for r in refused),
            "unverifiable_correctness": sum(r["correctness"] == "unverifiable" for r in delivered),
            "unavailable_support": sum(r["retrieval_support"] == "unavailable" for r in delivered),
        }
    require([metrics["baseline"][k] for k in
             ("fully_correct", "fully_correct_supported", "false_refusals", "correct_refusals")] ==
            [39, 37, 7, 6], "0.5 baseline")
    return rows, {"outcomes": totals, "known_errors": known, "known_error_groups": conditions,
                  "usable": usable, "outside_groups": outside_groups, **metrics}


def main(settings):
    started = monotonic()
    inventory = inspect_packages()
    require(compatible_host(inventory) and inventory["versions_match"] and
            inventory["available_cpu_cores"] >= 4, "offline CPU package and compute preflight")
    prompt = PROMPT.read_text()
    status = {"status": "running", "questions": 76, "substantive_candidates": 63}
    grader.core.write_json(RECEIPT, status)
    gold, contexts, baseline, _, states, _, chunks = grader.frozen()
    require(Counter(states.values()) == {"answer": 63, "refusal": 13}, "saved response population")
    payloads, initial, lengths, limit, (separator, tokens) = prepare(gold, contexts, baseline, states, prompt)
    model_path = model_mount()
    identity = {
        "protocol": RUN, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "model": MODEL_INPUT, "code_to_decision": MAPPING, "continuation_prefix": separator,
        "candidate_token_ids": tokens, "context_limit": limit, "threads": 4,
        "max_batch_size": BATCH_SIZE, "padded_token_budget": PADDED_TOKEN_BUDGET,
        "weight_sha256": grader.t.score.sha(model_path / "model.safetensors"),
        "tokenizer_sha256": grader.t.score.sha(model_path / "tokenizer.json"),
        "baseline_prediction_sha256": settings["inference"]["group_receipts"]["d2000"]["prediction_sha256"],
        "frozen_hashes": settings["inference"]["frozen_hashes"],
        "scorer_sha256": grader.t.score.sha(Path(__file__).resolve().parents[2] / "topic_closed_choice.py"),
    }
    private = WORK / "private_qwen_postcheck"
    private.mkdir()
    grader.core.write_json(private / "qwen_checkpoint_identity.json", identity)
    saved = load_checkpoint(identity)
    valid_ids = sorted(payloads)
    require(set(saved) <= set(gold) and all(
        (saved[q]["decision"] == initial[q]["decision"]) if q in initial else
        (q in payloads and saved[q]["prompt_tokens"] == lengths[q] and
         saved[q]["decision"] in ("SHOW", "REFUSE", "inference_failure"))
        for q in saved), "checkpoint input and outcome validation")
    metadata = {"scoring": {}}
    with (private / CHECKPOINT).open("x") as stream:
        for row in saved.values():
            stream.write(json.dumps(row) + "\n")

        def append(qid, **fields):
            require(qid not in saved, "one decision per ID")
            row = {"qid": qid, **fields}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            saved[qid] = row

        for qid, row in initial.items():
            if qid not in saved:
                append(qid, **row)
        if any(qid not in saved for qid in valid_ids):
            questions = [(None, payloads[qid]) for qid in valid_ids]
            judge = ClosedJudge(prompt, questions, MAPPING, metadata,
                                receipt_path=WORK / "qwen_candidate_preflight.json", review_previous=False)
            require(metadata["candidate_verification"]["token_ids"] == tokens and
                    all(judge.prefix_len + len(judge.tails[i]) == lengths[qid]
                        for i, qid in enumerate(valid_ids)), "same validated complete input at scoring")
            classify(judge, valid_ids, lengths, saved, append)
    require(set(saved) == set(gold), "all private decisions saved before audit join")

    _, _, _, _, ledger, _ = audit.read_baseline(settings["baseline"], settings["audit"])
    rows, metrics = aggregate(saved, ledger, gold, states)
    grader.t.write_csv(private / "qwen_postcheck.csv", rows)
    settings_used = {
        **identity, "system_prompt": prompt,
        "user_payload": "JSON with question, saved_answer and retrieved_passages in original prompt order",
        "upstream_model_reference": "Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "weight_pin_note": "Kaggle variation version 1 and observed file digests govern the run",
        "scoring": "deterministic argmax of the selected next-token logits (A first on exact ties)",
        "dtype": metadata["scoring"].get("dtype", "resumed"),
        "checked_single_token_boundaries": len(valid_ids),
        "max_prompt_tokens": max(lengths.values()),
        "packages": inventory["installed_packages"],
        "python": inventory["python"], "internet_enabled": False,
    }
    grader.core.write_json(private / "run_configuration.json", settings_used)

    examples = make_examples(rows, gold, contexts, baseline, chunks)
    bad = metrics["outcomes"]["input_failure"] + metrics["outcomes"]["inference_failure"]
    receipt = {"status": "complete" if not bad else "complete_with_failures",
               "questions": 76, "answerable": 67, "unanswerable": 9, "checked_candidates": 63,
               "new_correct_answers": 0, "examples": [item["type"] for item in examples],
               "elapsed_seconds": round(monotonic() - started, 2),
               "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "configuration": settings_used, **metrics}
    grader.core.write_json(private / "examples.json", examples)
    from cloud.d2000_evaluation.qwen_postcheck_report import render_report
    (private / "qwen_catch_up.md").write_text(render_report(receipt, examples))
    grader.core.write_json(RECEIPT, receipt)


def make_examples(rows, gold, contexts, baseline, chunks):
    import csv
    import re
    [source] = ROOT.rglob("paired_question_audit.csv")
    with source.open(newline="") as handle:
        grades = {r["question_id"]: r for r in csv.DictReader(handle)}
    def terms(text):
        return set(re.findall(r"[\w£]+", text.casefold()))

    result = []
    for title, match in (
        ("Caught error", lambda r: r["error_group"] in audit.KNOWN_ERROR and r["decision"] == "REFUSE"),
        ("Missed error", lambda r: r["error_group"] in audit.KNOWN_ERROR and r["decision"] == "SHOW"),
        ("Correct and supported answer blocked", lambda r: r["usable"] and r["decision"] == "REFUSE"),
    ):
        candidates = [row for row in rows if match(row)]
        if not candidates:
            continue
        row = max(candidates, key=lambda r: bool(grades[r["question_id"]]["t05_second_clause"]))
        qid = row["question_id"]
        grade = grades[qid]
        rationale = grade["t05_second_rationale"] or grade["t05_original_rationale"]
        clause = grade["t05_second_clause"]
        retrieved = contexts[qid]["chunks"]
        refs, _ = reference_package(gold[qid], chunks, retrieved)
        source = grade["t05_second_reference_id"] if clause else ""
        if not clause and refs:
            query = terms(rationale + " " + gold[qid]["gold_answer"])
            excerpts = [(sentence.strip(), f"R{i}", ref.get("source", {}))
                        for i, ref in enumerate(refs, 1)
                        for sentence in re.split(r"(?<=[.!?])\s+|\n", ref["text"])
                        if sentence.strip()]
            if excerpts:
                clause, source, _ = max(excerpts, key=lambda pair: len(terms(pair[0]) & query))
        index = int(source[1:]) - 1 if re.fullmatch(r"R[1-9][0-9]*", source) else -1
        metadata = refs[index].get("source", {}) if 0 <= index < len(refs) else {}
        result.append({"type": title, "question_id": qid, "question": gold[qid]["question"],
                       "answer": baseline[qid]["answer"], "qwen_decision": row["decision"],
                       "audit_correctness": row["correctness"], "audit_support": row["retrieval_support"],
                       "audit_rationale": rationale, "policy_clause": clause, "relative_passage": source,
                       "source": metadata, "interpretation_source": "prior blinded correctness audit"})
    return result
