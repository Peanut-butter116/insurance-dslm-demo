"""Run the approved Jev experiment only from the private Kaggle job."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cloud.d2000_evaluation import evidence_grade as grader

WORK = grader.WORK
ROOT = grader.t.score.INPUT
RECEIPT = WORK / "jev_postcheck_receipt.json"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
CATALOGUE = "https://api.typesafe.ai/v1/models"
KNOWN_ERROR = ("incorrect_only", "unsupported_only", "both")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def payload(config, question, answer, chunks):
    return {
        "model": config["model_requested"],
        "state": {"question": question, "answer": answer,
                  "retrieved_passages": grader.core.rag.format_context(chunks)},
        "questions": {
            "verdict": choice(config["rule"], config["decision_criteria"]),
            "reason": choice(config["reason_instructions"], config["reason_criteria"]),
            "passage": choice(config["passage_instructions"],
                              {"none": "No single extract is decisive.", **{
                                  f"extract_{i}": f"Extract {i} in the supplied retrieved passages."
                                  for i in range(1, len(chunks) + 1)}}),
        },
    }


def error_group(grade, support):
    wrong = grade == "incorrect"
    unsupported = support in {"partly_supported", "unsupported"}
    if wrong and unsupported:
        return "both"
    if wrong:
        return "incorrect_only"
    if unsupported:
        return "unsupported_only"
    return "outside_known_errors"


def decode(value, questions):
    model = value["model"]
    answers = value["answers"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model_missing")
    verdict = answers["verdict"]
    decision = verdict["choice"]
    if verdict["type"] != "choice" or decision not in {"show", "refuse"}:
        raise ValueError("invalid_choice")
    optional = {}
    for name in ("reason", "passage"):
        item = answers.get(name, {})
        selected = item.get("choice") if isinstance(item, dict) else None
        optional[name] = selected if isinstance(selected, str) and selected in questions[name]["criteria"] else None
    return {"outcome": decision, "model": model, **optional,
            "confidence": verdict.get("confidence"), "probabilities": verdict.get("probabilities")}


def send(body, api_key, config, opener):
    assert config["endpoint"] == ENDPOINT
    request = Request(ENDPOINT, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
                      headers={"Authorization": "Bearer " + api_key,
                               "Content-Type": "application/json", "Accept": "application/json"})
    for attempt in range(1, config["max_attempts"] + 1):
        recoverable = True
        delay = 2 ** attempt
        try:
            with opener.open(request, timeout=config["timeout_seconds"]) as response:
                value = json.load(response)
            return {**decode(value, body["questions"]), "attempts": attempt, "error": None}
        except HTTPError as error:
            code = error.code
            retry_after = error.headers.get("Retry-After", "")
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
            error.close()
            status = f"http_{code}"
            recoverable = code in {408, 425, 429, 500, 502, 503, 504, 529}
        except (URLError, TimeoutError, ConnectionError):
            status = "network_error_or_timeout"
        except (KeyError, ValueError, AttributeError, TypeError):
            status = "invalid_response"
        if not recoverable or attempt == config["max_attempts"]:
            return {"outcome": "technical_failure", "attempts": attempt, "error": status}
        time.sleep(delay)


def read_baseline(expected, grader_expected):
    gold, contexts, baseline, _, states, _, chunks = grader.frozen()
    [dataset_ledger] = sorted(ROOT.rglob("paired_baseline.csv"))
    [baseline_receipt] = sorted(ROOT.rglob("decision_baseline_receipt.json"))
    [audit_receipt] = sorted(ROOT.rglob("shared_correctness_receipt.json"))
    assert json.loads(baseline_receipt.read_text()) == expected
    assert json.loads(audit_receipt.read_text()) == grader_expected
    with dataset_ledger.open(newline="") as handle:
        saved_rows = list(csv.DictReader(handle))
    indexed = {row["question_id"]: row for row in saved_rows}
    assert len(saved_rows) == len(indexed) == len(gold) == 76 and set(indexed) == set(gold)
    counts = Counter()
    for qid, row in indexed.items():
        assert row["answerable"] == str(gold[qid]["answerable"])
        assert states[qid] == row["t05_visible_outcome"]
        counts["answerable"] += gold[qid]["answerable"]
        counts[states[qid]] += 1
    assert counts == {"answerable": 67, "answer": 63, "refusal": 13}
    return gold, contexts, baseline, states, indexed, chunks


def metrics(rows, allowed):
    counted = [row for row in rows if row["outcome"] in allowed]
    return {
        "fully_correct_answerable": sum(r["answerable"] and r["correctness"] == "fully_correct" for r in counted),
        "fully_correct_supported_answerable": sum(r["usable"] for r in counted),
        "unsupported_unanswerable": sum(not r["answerable"] and r["error_group"] in ("unsupported_only","both")
                                         for r in counted),
        "unverifiable_correctness": sum(r["correctness"] == "unverifiable" for r in counted),
        "unavailable_support": sum(r["retrieval_support"] == "unavailable" for r in counted),
    }


def summarize(rows, effective):
    outcomes = Counter(row["outcome"] for row in rows)
    groups = {group: dict(Counter(row["outcome"] for row in rows if row["error_group"] == group))
              for group in KNOWN_ERROR}
    errors = Counter(row["outcome"] for row in rows if row["error_group"] in KNOWN_ERROR)
    usable = Counter(row["outcome"] for row in rows if row["usable"])
    assert sum(errors.values()) == 18 and sum(usable.values()) == 37
    assert [sum(groups[g].values()) for g in KNOWN_ERROR] == [9, 4, 5]
    baseline = metrics(rows, {"show", "refuse", "technical_failure"})
    assert [baseline[k] for k in ("fully_correct_answerable", "fully_correct_supported_answerable",
                                  "unsupported_unanswerable")] == [39, 37, 1]
    t = outcomes["technical_failure"]
    return {
        "status": "complete" if not t else "incomplete_checks",
        "questions": 76, "answerable": 67, "unanswerable": 9,
        "outcomes": dict(outcomes), "known_errors": dict(errors), "known_error_groups": groups,
        "usable_answers": dict(usable), "baseline": baseline, "postcheck_show_only": metrics(rows, {"show"}),
        "newly_delivered_correct_supported": 0,
        "flags_outside_known_errors_and_usable": outcomes["refuse"] - errors["refuse"] - usable["refuse"],
        "technical_failure_reasons": dict(Counter(r["technical_error"] for r in rows if r["outcome"] == "technical_failure")),
        "effective_configuration": effective,
    }


def run(config, expected, grader_expected):
    if os.environ.get("TECHM_TYPESAFE_DESTINATION_APPROVED") != ENDPOINT:
        raise PermissionError("Missing recorded approval for TypeSafe destination")
    if not WORK.is_dir() or not ROOT.is_dir():
        raise RuntimeError("Private Kaggle required")
    try:
        from kaggle_secrets import UserSecretsClient
        api_key = UserSecretsClient().get_secret(config["credential"])
    except Exception:
        grader.core.write_json(RECEIPT, {"status": "blocked", "reason": "Kaggle secret unavailable",
                                         "credential": config["credential"]})
        return
    if not api_key or not api_key.strip():
        grader.core.write_json(RECEIPT, {"status": "blocked", "reason": "Kaggle secret empty",
                                         "credential": config["credential"]})
        return
    opener = build_opener(NoRedirect())
    request = Request(CATALOGUE, headers={"Authorization": "Bearer " + api_key, "Accept": "application/json"})
    try:
        with opener.open(request, timeout=config["timeout_seconds"]) as response:
            models = json.load(response)["models"]
        available = any(card["name"] == config["model_requested"] for card in models)
    except HTTPError as error:
        grader.core.write_json(RECEIPT, {"status": "blocked", "reason": f"model_catalogue_http_{error.code}"})
        error.close()
        return
    except (URLError, TimeoutError, ConnectionError, ValueError, KeyError, TypeError):
        grader.core.write_json(RECEIPT, {"status": "blocked", "reason": "model_catalogue_unavailable"})
        return
    if not available:
        grader.core.write_json(RECEIPT, {"status": "blocked", "reason": "jev-latest unavailable to the authenticated account"})
        return

    gold, contexts, baseline, states, ledger, chunks = read_baseline(expected, grader_expected)
    private = WORK / "private_jev_postcheck"
    private.mkdir()
    rows = []
    with (private / "checks.jsonl").open("x") as journal:
        for qid in sorted(gold):
            old = ledger[qid]
            correct = old["t05_correctness"]
            support = old["t05_support"]
            substantive = states[qid] == "answer"
            if substantive:
                body = payload(config, gold[qid]["question"], baseline[qid]["answer"], contexts[qid]["chunks"])
                vote = send(body, api_key, config, opener)
            else:
                vote = {"outcome": "baseline_refusal", "attempts": 0}
            row = {"question_id": qid, "answerable": gold[qid]["answerable"], "baseline_kind": states[qid],
                   "correctness": correct, "retrieval_support": support,
                   "usable": gold[qid]["answerable"] and substantive and correct == "fully_correct" and support == "fully_supported",
                   "error_group": error_group(correct, support) if substantive else "outside_known_errors",
                   "outcome": vote["outcome"], "model": vote.get("model"), "reason": vote.get("reason"),
                   "passage": vote.get("passage"), "confidence": vote.get("confidence"),
                   "probabilities": json.dumps(vote.get("probabilities")), "attempts": vote["attempts"],
                   "technical_error": vote.get("error")}
            rows.append(row)
            journal.write(json.dumps(row) + "\n")
            journal.flush()
            if len(rows) % 10 == 0:
                print(json.dumps({"accounted_for": len(rows), "total": 76}), flush=True)
    grader.t.write_csv(private / "jev_postcheck.csv", rows)
    actual = dict(Counter(r["model"] for r in rows if r["model"]))
    effective = {"model_versions_returned": actual, "sdk": None, "python": platform.python_version(),
                 "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
    grader.core.write_json(private / "effective_configuration.json", {**config, **effective})
    summary = summarize(rows, effective)
    grader.core.write_json(RECEIPT, summary)
    write_report(private, summary, rows, gold, baseline, contexts, chunks)


def write_report(private, receipt, rows, gold, baseline, contexts, chunks):
    from scripts.run_semantic_judge import reference_package

    report = ["# Jev post-generation check", "",
              "All results use saved 0.5 responses. Technical failures are separate from Jev's refusal labels.", "",
              "| Result | Flagged | Would reach user | Technical failure |", "| --- | ---: | ---: | ---: |"]
    tables = {"18 known incorrect or unsupported": receipt["known_errors"],
              "37 fully correct and fully supported": receipt["usable_answers"], **receipt["known_error_groups"]}
    for label, totals in tables.items():
        report.append(f"| {label} | {totals.get('refuse',0)} | {totals.get('show',0)} | {totals.get('technical_failure',0)} |")
    report.extend(["", "| Outcome | Baseline | Would be shown |", "| --- | ---: | ---: |"])
    for key, label, denominator in (
        ("fully_correct_answerable", "Fully correct on answerable questions", 67),
        ("fully_correct_supported_answerable", "Fully correct and fully supported", 67),
        ("unsupported_unanswerable", "Unsupported claims on unanswerable questions", 9),
    ):
        report.append(f"| {label} | {receipt['baseline'][key]}/{denominator} | "
                      f"{receipt['postcheck_show_only'][key]}/{denominator} |")
    errors, usable, outcomes = (receipt[key] for key in ("known_errors", "usable_answers", "outcomes"))
    report.extend([
        "",
        f"Jev flagged {outcomes.get('refuse', 0)} of 63 substantive answers. "
        f"{receipt['flags_outside_known_errors_and_usable']} flagged answers lay outside the two headline groups. "
        f"The original 13 refusals remain baseline refusals. No new answers were generated.",
        "",
        f"Baseline unverifiable correctness: {receipt['baseline']['unverifiable_correctness']}. "
        f"Baseline unavailable support: {receipt['baseline']['unavailable_support']}. "
        f"Among would-show responses those counts are "
        f"{receipt['postcheck_show_only']['unverifiable_correctness']} and "
        f"{receipt['postcheck_show_only']['unavailable_support']}.",
        "",
        f"Jev flagged {errors.get('refuse', 0)} of the 18 known incorrect or unsupported answers and preserved "
        f"{usable.get('show', 0)} of the 37 fully correct, policy-supported answers. "
        f"It missed {errors.get('show', 0)} known errors and flagged {usable.get('refuse', 0)} fully correct, supported answers. "
        f"{outcomes.get('technical_failure', 0)} of the 63 checks remain incomplete.",
        "",
        "## Question examples", "",
    ])
    for label, group, outcome in (
        ("Caught error", lambda r: r["error_group"] in KNOWN_ERROR, "refuse"),
        ("Missed error", lambda r: r["error_group"] in KNOWN_ERROR, "show"),
        ("Fully correct and supported answer flagged", lambda r: r["usable"], "refuse"),
    ):
        matches = [row for row in rows if group(row) and row["outcome"] == outcome]
        if not matches:
            continue
        row = next((r for r in matches if (r["passage"] or "").startswith("extract_")), matches[0])
        qid = row["question_id"]
        retrieved = contexts[qid]["chunks"]
        report.extend([f"### {label}", "", gold[qid]["question"], "", baseline[qid]["answer"], "",
                       f"Blinded audit: {row['correctness']}, {row['retrieval_support']}. Jev reason: {row['reason'] or 'unavailable'}.", ""])
        passage = row["passage"] or ""
        if passage.startswith("extract_"):
            index = int(passage.split("_")[-1]) - 1
            report.extend([f"Jev selected original extract {index + 1}.", "",
                           *["    " + line for line in retrieved[index]["text"].splitlines()], ""])
        refs, _ = reference_package(gold[qid], chunks, retrieved)
        if refs:
            report.extend(["Benchmark policy excerpts for private manual verification", ""])
            for ref in refs:
                report.extend(["    " + line for line in ref["text"].splitlines()])
                report.append("")
    (private / "jev_catch_up.md").write_text("\n".join(report), encoding="utf-8")
