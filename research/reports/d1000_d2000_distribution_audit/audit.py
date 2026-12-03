"""Read-only motor insurance audit. Run inside an approved private workspace."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib import request
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
RUNS = ("D1000", "D2000")
SOURCE_PINS = {
    "D1000": ("b7b0c3a1c4d1a8ffb11f3efe720470e68d2001a801f118047405dcc3b73ac047", 1000),
    "D2000": ("becec1a105a82f4d26af8fb566dd0452bd394c288a30757c38774a7ad47069c3", 1988),
}
CONTENT_KEYS = ("question", "context", "answer", "insurer", "product", "policy_id",
                "policy_version", "source_id", "evidence_text", "citation_ids")
SCENARIOS = set("""theft accidental_damage windscreen_damage breakdown damage_during_repair
courtesy_replacement_vehicle driving_abroad driving_another_vehicle policy_administration
other unclear""".split())
INTENTS = set("""cover_eligibility exclusion limit_excess claims_procedure policy_service
definition other unclear""".split())
TARGETS = {"substantive_answer", "refusal", "mixed", "unclear"}
EVIDENCE = {"fully_answerable", "partially_answerable", "unsupported"}
MARKERS = {
    "this isn't addressed in the policy wording i have please refer to a policy handler",
    "the policy documents i have don't answer that please check with an insurer or broker",
}
FIELDS = ("primary_scenario", "question_intent", "recorded_answerability", "target_behaviour",
          "evidence_answerability", "generation_model", "data_origin", "insurer",
          "policy_booklet", "policy_version")


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def is_fixed_refusal(target):
    normalised = re.sub(r"[^\w' ]+", " ", target.casefold().replace("’", "'"))
    return " ".join(normalised.split()) in MARKERS


def content_hash(row):
    return digest([row.get(key) for key in CONTENT_KEYS])


def load_source(run, manifest_path):
    pin, count = SOURCE_PINS[run]
    if sha(manifest_path) != pin:
        raise ValueError(f"{run} source manifest hash differs from the pinned export.")
    manifest = json.loads(manifest_path.read_text())
    filename = manifest_path.name.removesuffix("_manifest.json") + ".jsonl"
    path = manifest_path.with_name(filename)
    if sha(path) != manifest["files"][filename]:
        raise ValueError(f"{run} JSONL checksum differs from its manifest.")
    rows = read_rows(path)
    ids = [row["example_id"] for row in rows]
    if len(ids) != count or len(ids) != len(set(ids)) or sorted(ids) != sorted(manifest["record_ids"]):
        raise ValueError(f"{run} source rows do not reconcile with the manifest.")
    return {row["example_id"]: row for row in rows}


def cohorts(left, right):
    result = [{}, {}]
    for i, (own, other) in enumerate(((left, right), (right, left))):
        by_hash = Counter(content_hash(row) for row in other.values())
        own_hashes = Counter(content_hash(row) for row in own.values())
        for eid, row in own.items():
            key = content_hash(row)
            if eid in other:
                cohort = ("shared_unchanged" if digest(row) == digest(other[eid])
                          else "shared_id_content_changed" if key != content_hash(other[eid])
                          else "shared_id_metadata_changed")
            elif by_hash[key] == own_hashes[key] == 1:
                cohort = "same_content_different_id"
            elif by_hash[key]:
                cohort = "ambiguous_content_match"
            else:
                cohort = f"{RUNS[i]}_only"
            result[i][eid] = cohort
    return result


def load_training(run, source, args):
    path, manifest_path, hashes_path, tokenizer_path = args
    manifest = json.loads(manifest_path.read_text())
    hashes = json.loads(hashes_path.read_text())
    if run == "D1000" and sha(manifest_path) != (
        "d412f592d023c5be246c741cf0d04361eb8096f2ec5d8f0ce265603eb72acb32"
    ):
        raise ValueError("D1000 split manifest differs from the historical artifact.")
    if sha(path) != hashes[path.name]:
        raise ValueError(f"{run} training JSONL checksum differs from its bundle hashes.")
    rows = read_rows(path)
    train_ids = set(manifest["train_ids"])
    heldout = set(manifest["validation_ids"]) | set(manifest.get("test_ids", []))
    if not rows or not heldout or train_ids & heldout:
        raise ValueError(f"{run} cannot verify train and held-out separation.")
    ids = [row.get("source_record_id") for row in rows]
    valid_ids = [eid for eid in ids if eid]
    if set(valid_ids) & heldout or set(valid_ids) - train_ids:
        raise ValueError(f"{run} training export has an unexpected ID.")
    if len(rows) != manifest.get("train_rows", len(manifest["train_ids"])):
        raise ValueError(f"{run} training export row count differs from its manifest.")
    if run == "D1000" and Counter(ids) != Counter(manifest["train_ids"]):
        raise ValueError("D1000 training export does not reconcile to the split IDs.")
    tokenizer = None
    if any("labels" in row for row in rows):
        if tokenizer_path == "-":
            raise ValueError(f"{run} requires its pinned local tokenizer for tokenized targets.")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, fix_mistral_regex=True)

    for row in rows:
        eid = row.get("source_record_id")
        src = source.get(eid)
        association = "id_match" if src is not None else "unlinked"
        fingerprint = None
        if "labels" in row:
            labels, tokens = row["labels"], row["input_ids"]
            first = next((i for i, label in enumerate(labels) if label != -100), len(labels))
            if first == len(labels) or labels[first:] != tokens[first:]:
                raise ValueError(f"{run} has an unexpected supervised token span.")
            fingerprint = digest([tokens, labels, row.get("attention_mask")])
            target = tokenizer.decode(labels[first:], skip_special_tokens=True)
            question = passage = None
            if src and manifest.get("prompt_version") == "production-context-citations-refusal/1":
                from experiments.prepare_milestone_sft import messages
                from experiments.core import token_ids
                prompt = messages(src)[:-1]
                if token_ids(tokenizer, prompt, generation=True) == tokens[:first]:
                    question, passage = src["question"], src["context"]
                    association = "id_and_prompt_verified"
        else:
            # Text export adapter expects the exact model-visible question and passage.
            question, passage, target = row.get("question"), row.get("context"), row.get("assistant")
            if not eid and question and passage and target:
                key = tuple(row.get(field) for field in
                            ("question", "context", "assistant", "insurer", "policy_id", "policy_version"))
                matches = [item for item in source.values() if key == tuple(
                    item.get(field) for field in
                    ("question", "context", "answer", "insurer", "policy_id", "policy_version"))]
                if len(matches) == 1:
                    src = matches[0]
                    eid = src["example_id"]
                    if eid not in train_ids:
                        raise ValueError(f"{run} content match is outside the train split.")
                    association = "content_match"
        yield eid, src, question, passage, target, association, fingerprint


class DirectOnly(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Classifier:
    def __init__(self, cfg, output):
        self.codebook = (HERE / "CODEBOOK.md").read_text()
        prompts = (HERE / "PROMPTS.md").read_text()
        self.prompts = dict(re.findall(r"^# (\w+)\n([^#]+)", prompts, re.MULTILINE))
        self.cfg, self.calls = cfg, 0
        self.failures = {}
        self.settings = None
        self.cache = sqlite3.connect(output / "classifier.sqlite3")
        self.cache.execute("CREATE TABLE IF NOT EXISTS labels (key TEXT PRIMARY KEY, result TEXT)")
        if not cfg:
            return
        url = urlsplit(cfg["endpoint"])
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if ((url.scheme != "https" and not (url.scheme == "http" and loopback))
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("Use an approved HTTPS or loopback inference endpoint without URL credentials.")
        if not cfg["approval_reference"] or not cfg["model_version"] or not cfg["response_model"]:
            raise ValueError("Provide the approval reference, pinned version and exact response model.")
        self.settings = {"model": cfg["model"], "temperature": 0, "top_p": 1,
                         "max_tokens": 512, "stream": False,
                         "response_format": {"type": "json_object"}}
        self.headers = {"Content-Type": "application/json"}
        if cfg.get("api_key_env"):
            self.headers["Authorization"] = "Bearer " + os.environ[cfg["api_key_env"]]
        self.opener = request.build_opener(DirectOnly())

    def classify(self, task, payload):
        if not self.cfg:
            return {}, "pending_endpoint"
        prompt = self.codebook + "\n" + self.prompts[task]
        config_id = [self.cfg[key] for key in ("endpoint", "model_version", "response_model")]
        key = digest([task, payload, prompt, self.settings, config_id])
        cached = self.cache.execute("SELECT result FROM labels WHERE key=?", (key,)).fetchone()
        if cached:
            return json.loads(cached[0]), "classified"
        if key in self.failures:
            return {}, self.failures[key]
        body = {**self.settings, "messages": [{"role": "system", "content": prompt},
                                              {"role": "user", "content": dump(payload)}]}
        self.calls += 1
        try:
            req = request.Request(self.cfg["endpoint"], data=dump(body).encode(), headers=self.headers)
            with self.opener.open(req, timeout=120) as response:
                result = json.load(response)
            if result["model"] != self.cfg["response_model"]:
                raise ValueError("unexpected_response_model")
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError("incomplete_reply")
            label = json.loads(choice["message"]["content"])
            validate(task, payload, label)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            status = "failed_" + (str(exc) if str(exc) in {
                "unexpected_response_model", "incomplete_reply"
            } else type(exc).__name__)
            self.failures[key] = status
            return {}, status
        with self.cache:
            self.cache.execute("INSERT INTO labels VALUES (?, ?)", (key, dump(label)))
        return label, "classified"


def validate(task, payload, result):
    if task == "scenario":
        secondary = result["secondary_scenarios"]
        primary = result["primary_scenario"]
        assert_keys = {"primary_scenario", "secondary_scenarios", "question_intent"}
        valid = (primary in SCENARIOS and isinstance(secondary, list)
                 and len(secondary) == len(set(secondary))
                 and set(secondary) <= SCENARIOS - {"other", "unclear", primary}
                 and result["question_intent"] in INTENTS)
    elif task == "evidence":
        evidence, quote = result["evidence_answerability"], result["quote"]
        assert_keys = {"evidence_answerability", "quote"}
        valid = (evidence in EVIDENCE and isinstance(quote, str) and
                 ((quote == "") if evidence == "unsupported"
                  else (bool(quote.strip()) and len(quote) <= 300 and quote in payload["passage"])))
    else:
        assert_keys = {"target_behaviour"}
        valid = result["target_behaviour"] in TARGETS
    if not valid or set(result) != assert_keys:
        raise ValueError("Invalid label or policy quote")


def audit_row(classifier, run, view, index, eid, src, question, passage, target, linkage, cohort,
              fingerprint=None):
    src = src or {}
    output = {"run": run, "view": view, "row": index, "example_id": eid, "lineage": linkage,
              "cohort": cohort, "record_sha256": digest(src) if src else None,
              "source_content_sha256": content_hash(src) if src else None,
              "training_input_sha256": fingerprint or (
                  digest([question, passage, target, src.get("insurer"),
                          src.get("policy_id"), src.get("policy_version")])
                  if view == "training" and question else None),
              **{key: src.get(key) or "missing" for key in
                 ("generation_model", "data_origin", "insurer", "policy_version")},
              "recorded_answerability": src.get("answerability") or "missing",
              "policy_booklet": src.get("policy_id") or "missing"}
    if question:
        result, status = classifier.classify("scenario", {"question": question})
        output.update(result, scenario_status=status)
    else:
        output.update(primary_scenario="unclear", question_intent="unclear", scenario_status="question_unavailable")
    if not isinstance(passage, str) or not passage.strip():
        output.update(evidence_answerability="evidence_unavailable", evidence_status="passage_unavailable")
    elif not question:
        output.update(evidence_status="question_unavailable")
    else:
        result, status = classifier.classify("evidence", {"question": question, "passage": passage})
        output.update(result, evidence_status=status)
    if view == "source":
        output.update(target_behaviour="not_applicable", target_status="not_applicable")
    elif not isinstance(target, str) or not target.strip():
        output.update(target_behaviour="unclear", target_status="target_unavailable")
    elif is_fixed_refusal(target):
        output.update(target_behaviour="refusal", target_status="fixed_template")
    else:
        result, status = classifier.classify("target", {"question": question or "", "assistant": target})
        output.update(result, target_status=status)
    return output


def compare(left, right, field):
    counts = [Counter(row.get(field, "pending_or_failed") for row in side) for side in (left, right)]
    output = []
    for label in sorted(counts[0].keys() | counts[1].keys()):
        a, b = (count[label] for count in counts)
        pa = 100 * a / len(left) if left else None
        pb = 100 * b / len(right) if right else None
        delta = round(pb - pa, 4) if pa is not None and pb is not None else None
        output.append({"label": label, "D1000_count": a if left else None, "D1000_n": len(left),
                       "D1000_pct": pa, "D2000_count": b if right else None, "D2000_n": len(right),
                       "D2000_pct": pb, "change_pp": delta})
    return sorted(output, key=lambda row: (-abs(row["change_pp"] or 0), row["label"]))


def distribution_markdown(comparison, additions):
    lines = []
    for field, table in comparison.items():
        extra = {row["label"]: row for row in additions[field]}
        lines.extend((f"### {field.replace('_', ' ').capitalize()}", "",
                      "| Label | D1000 count / n (%) | D2000 count / n (%) | Change (pp) | D2000-only count / n (%) |",
                      "| --- | ---: | ---: | ---: | ---: |"))
        for row in table:
            def cell(data, arm):
                n, pct = data[f"{arm}_n"], data[f"{arm}_pct"]
                return f"{data[f'{arm}_count']:,} / {n:,} ({pct:.2f}%)" if n else "Unavailable"

            label = row["label"].replace("|", "\\|").replace("\n", " ")
            delta = f"{row['change_pp']:+.2f}" if row["change_pp"] is not None else "Unavailable"
            added = extra.get(row["label"])
            if added:
                added_cell = cell(added, "D2000")
            elif extra:
                added_cell = f"0 / {next(iter(extra.values()))['D2000_n']:,} (0.00%)"
            else:
                added_cell = "Unavailable"
            lines.append(f"| {label} | {cell(row, 'D1000')} | {cell(row, 'D2000')} | {delta} | {added_cell} |")
        lines.append("")
    return "\n".join(lines)


def rate(rows):
    count = sum(row.get("target_behaviour") == "refusal" for row in rows)
    missing = sum(row.get("target_behaviour", "unclear") == "unclear" for row in rows)
    return {"refusals": count, "rows": len(rows), "unknown_target": missing,
            "pct": round(100 * count / len(rows), 4) if rows else None}


def rate_comparison(left, right):
    a, b = rate(left), rate(right)
    return dict(zip(RUNS, (a, b)), change_pp=(
        round(b["pct"] - a["pct"], 4) if a["pct"] is not None and b["pct"] is not None else None))


def summarise(rows, inventories):
    by_view = {view: [[row for row in rows if row["view"] == view and row["run"] == run]
                      for run in RUNS] for view in ("source", "training")}
    output = {"inventories": inventories, "views": {}}
    for view, (left, right) in by_view.items():
        fields = FIELDS if view == "training" else tuple(f for f in FIELDS if f != "target_behaviour")
        additions = [row for row in right if row["cohort"] == "D2000_only"]
        output["views"][view] = {
            "denominators": {run: len(side) if view == "source" or
                             inventories[run]["training_rows"] is not None else None
                             for run, side in zip(RUNS, (left, right))},
            "cohorts": {run: dict(Counter(r["cohort"] for r in side))
                        for run, side in zip(RUNS, (left, right))},
            "comparison": {field: compare(left, right, field) for field in fields},
            "D2000_only": {"rows": len(additions), "distributions": {
                field: compare([], additions, field) for field in fields}},
            "status": {run: {
                key: dict(Counter(row[key] for row in side))
                for key in ("scenario_status", "evidence_status", "target_status", "lineage")}
                for run, side in zip(RUNS, (left, right))}
        }
    left, right = by_view["training"]
    categories = sorted({row.get("primary_scenario", "pending_or_failed") for row in left + right})
    output["refusal_by_scenario"] = {
        scenario: rate_comparison(*([
            row for row in side if row.get("primary_scenario", "pending_or_failed") == scenario
        ] for side in (left, right))) for scenario in categories}
    output["refusal_by_scenario_D2000_only"] = {
        scenario: rate([row for row in right if row["cohort"] == "D2000_only"
                        and row.get("primary_scenario", "pending_or_failed") == scenario])
        for scenario in categories}
    output["fully_answerable_refusal"] = rate_comparison(*([
        row for row in side if row.get("evidence_answerability") == "fully_answerable"
    ] for side in (left, right)))
    output["evidence_unavailable"] = dict(zip(RUNS, (
        sum(row.get("evidence_answerability") == "evidence_unavailable" for row in side)
        for side in (left, right))))
    output["evidence_pending_or_failed"] = dict(zip(RUNS, (
        sum("evidence_answerability" not in row for row in side) for side in (left, right))))
    unique = []
    output["training_repeats"] = {}
    for run, side in zip(RUNS, (left, right)):
        seen = set()
        deduplicated = []
        for row in side:
            key = row["training_input_sha256"]
            if key and key in seen:
                continue
            deduplicated.append(row)
            if key:
                seen.add(key)
        unique.append(deduplicated)
        output["training_repeats"][run] = {
            "exact_repeated_rows": len(side) - len(deduplicated),
            "fingerprint_unavailable": sum(r["training_input_sha256"] is None for r in side),
            "deduplicated_refusal_rate": rate(deduplicated),
            "weighted_refusal_rate": rate(side),
        }
    output["training_mix_without_repeats"] = {field: compare(*unique, field)
                                               for field in ("primary_scenario", "target_behaviour")}
    output["scenario_refusal_contributions"] = []
    if left and right:
        # Decompose the overall rate change into composition and within-scenario
        # change. Attribute all contributions from new or lost scenarios to mix.
        for scenario, data in output["refusal_by_scenario"].items():
            a, b = (data[run] for run in RUNS)
            if a["unknown_target"] or b["unknown_target"] or scenario in ("unclear", "pending_or_failed"):
                continue
            p0, p1 = a["rows"] / len(left), b["rows"] / len(right)
            r0 = (a["pct"] if a["pct"] is not None else b["pct"]) / 100
            r1 = (b["pct"] if b["pct"] is not None else a["pct"]) / 100
            output["scenario_refusal_contributions"].append({
                "scenario": scenario, "D1000": a, "D2000": b,
                "mix_pp": (p1 - p0) * (r1 + r0) * 50,
                "within_pp": (r1 - r0) * (p1 + p0) * 50})
    return output


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def review_rows(rows):
    priorities = {("fully_answerable", "refusal"): 1, ("fully_answerable", "mixed"): 2,
                  ("partially_answerable", "refusal"): 2}
    candidates = []
    for row in rows:
        priority = priorities.get((row.get("evidence_answerability"), row.get("target_behaviour")))
        if priority:
            candidates.append({key: row.get(key) for key in
                               ("run", "row", "example_id", "primary_scenario", "target_behaviour",
                                "evidence_answerability", "quote", "cohort")}
                              | {"priority": priority, "review_status": "awaiting_review"})
    return sorted(candidates, key=lambda row: (row["priority"], row["run"] != "D2000", row["row"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1000-source", type=Path, required=True, help="Pinned source manifest path")
    parser.add_argument("--d2000-source", type=Path, required=True, help="Pinned source manifest path")
    for name in ("d1000", "d2000"):
        parser.add_argument(f"--{name}-training", type=Path, nargs=4,
                            metavar=("JSONL", "SPLIT_MANIFEST", "HASHES", "TOKENIZER_DIR"))
    parser.add_argument("--endpoint-config", type=Path, help="Private approved endpoint config JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Audit fixed sample of 24 source and 24 training rows per run")
    args = parser.parse_args()
    output = args.output.resolve()
    if any((parent / ".git").exists() for parent in (output, *output.parents)):
        parser.error("Choose a private output directory outside Git repositories.")
    os.umask(0o077)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.stat().st_mode & 0o077:
        parser.error("Use a private output directory with mode 0700.")
    sources = [load_source(run, path) for run, path in zip(RUNS, (args.d1000_source, args.d2000_source))]
    groups = cohorts(*sources)
    config = json.loads(args.endpoint_config.read_text()) if args.endpoint_config else None
    classifier = Classifier(config, output)
    rows = []
    inventories = {}
    for run, source, lineage, train_args in zip(RUNS, sources, groups, (args.d1000_training, args.d2000_training)):
        train = list(load_training(run, source, train_args)) if train_args else []
        inventories[run] = {"source_rows": len(source), "training_rows": len(train) if train_args else None,
                            "source_manifest_sha256": SOURCE_PINS[run][0],
                            "training_jsonl_sha256": sha(train_args[0]) if train_args else None,
                            "split_manifest_sha256": sha(train_args[1]) if train_args else None}
        source_rows = [(eid, src, src.get("question"), src.get("context"), None, "source_id", None)
                       for eid, src in source.items()]
        for view, population in (("source", source_rows), ("training", train)):
            indexed = list(enumerate(population, 1))
            if args.pilot:
                indexed = sorted(indexed, key=lambda item: digest(["motor-insurance-audit-pilot-v1",
                                 view, item[1][0], item[0]]))[:24]
            for index, (*item, fingerprint) in indexed:
                rows.append(audit_row(classifier, run, view, index, *item,
                                      lineage.get(item[0], "unlinked"), fingerprint))
    dest = output / ("pilot" if args.pilot else "full")
    dest.mkdir(mode=0o700, exist_ok=True)
    with (dest / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(dump(row) + "\n")
    summary = summarise(rows, inventories)
    review = review_rows(rows)
    summary["awaiting_manual_review"] = len(review)
    summary["model_calls"] = classifier.calls
    summary["classifier"] = {
        "status": "configured" if config else "blocked_no_approved_endpoint",
        "codebook_sha256": sha(HERE / "CODEBOOK.md"),
        "prompts_sha256": sha(HERE / "PROMPTS.md"),
        "requested_decoding": classifier.settings,
        "server_reported_decoding": config.get("server_reported_decoding") if config else None,
        "model_version": config["model_version"] if config else None,
        "response_model": config["response_model"] if config else None,
        "approval_reference": config["approval_reference"] if config else None,
    }
    review_table = ["| Run | ID | Scenario | Target | Evidence | Policy excerpt |",
                    "| --- | --- | --- | --- | --- | --- |"]
    for row in review[:12]:
        cells = [str(row.get(key) or "unavailable").replace("|", "\\|").replace("\n", " ")
                 for key in ("run", "example_id", "primary_scenario",
                             "target_behaviour", "evidence_answerability", "quote")]
        review_table.append("| " + " | ".join(cells) + " |")
    write_json(dest / "comparison.json", summary)
    comparison = ["# Audit comparison"]
    for view, section in summary["views"].items():
        comparison.extend((f"## {view.capitalize()} view",
                           distribution_markdown(section["comparison"],
                                                 section["D2000_only"]["distributions"])))
    (dest / "comparison.md").write_text("\n\n".join(comparison) + "\n")
    write_json(dest / "review.json", review)
    (dest / "review.md").write_text("\n".join(review_table) + "\n")
    print(f"{dest}: {len(rows)} rows, {classifier.calls} endpoint calls, {len(review)} review candidates")


if __name__ == "__main__":
    main()
