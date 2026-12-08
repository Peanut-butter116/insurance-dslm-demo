"""Paired D2000 SFT + RAG temperature evaluation, with private resumable rows."""
import argparse
import collections
import copy
import csv
import hashlib
from html import escape
import importlib.metadata
import itertools
import json
from pathlib import Path
import time

from cloud.d2000_evaluation import infer, score
from experiments import core
from experiments.six_model_benchmark import normalise_answer

WORK = score.WORK
RECEIPT = WORK / "temperature_run_receipt.json"
CHECKPOINT = WORK / "temperature_private_predictions.jsonl"
BASE_EXPECTED = dict(false_refusals=(7, 67), correct_refusals=(6, 9), parsed=(70, 76), citations=(85, 91))
MODEL = {"id": "unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit",
         "revision": "8491af399e7ad92759da849790a5f7e6c2fdfbc4", "class": "mistral3"}


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(expected):
    receipt, root, gold, contexts, responses = score.inputs()
    require = score.require
    require(receipt == expected, "published baseline inference receipt identity")
    tasks = {row["qid"]: row for row in core.rows(root / "evaluation/tasks.jsonl") if row["mode"] == "openbook"}
    baseline = {qid: responses["d2000", "sft-rag", qid] for qid in tasks}
    require(len(tasks) == 76 and set(tasks) == set(gold) and set(tasks) <= set(contexts), "frozen paired IDs")
    for qid, task in tasks.items():
        question = gold[qid]["question"]
        passages = core.rag.format_context(contexts[qid]["chunks"])
        require(task["messages"][-1] == {"role": "user", "content": question}
                and sum(passages in m["content"] for m in task["messages"] if m["role"] == "system") == 1,
                "exact frozen passages, order and question")
        row = baseline[qid]
        require(row["task_id"] == qid + "/openbook" and row["model"] == MODEL, "saved row and base model identity")
    return receipt, root, gold, contexts, tasks, baseline


def detects_refusal(answer, detector, *, normalize_apostrophes=False):
    # Only the refusal detector sees normalized text. Keep the original
    # answer for the citation check, saved outputs, and evidence review.
    if normalize_apostrophes:
        answer = answer.translate({0x2018: "'", 0x2019: "'"})
    return detector.is_abstention_assertion(
        answer, abstain_sentence=core.common.ABSTAIN_SENTENCE,
        citation_re=core.common.CITATION_RE)


def metrics(rows, gold, contexts, *, normalize_apostrophes=False):
    detector = core.load_module("_temperature_d1000_abstention", "eval/abstention.py")
    counts = collections.Counter()
    status = {}
    for qid, row in rows.items():
        answer = row["answer"]
        refused = detects_refusal(answer, detector, normalize_apostrophes=normalize_apostrophes)
        cite = core.rag.verify_citations(answer, contexts[qid]["chunks"])
        counts["parsed"] += int(refused or cite["n_total"] > 0)
        counts["resolved"] += cite["n_supported"]
        counts["citations"] += cite["n_total"]
        counts["false_refusals" if gold[qid]["answerable"] else "correct_refusals"] += int(refused)
        content = core.common.CITATION_RE.sub("", answer)
        usable = row["final_answer_present"] and any(ch.isalnum() for ch in content)
        status[qid] = "refusal" if refused else "answer" if usable else "indeterminate"
        counts["hit_cap"] += int(row["output_tokens"] >= 700)
    return {"false_refusals": (counts["false_refusals"], sum(g["answerable"] for g in gold.values())),
            "correct_refusals": (counts["correct_refusals"], sum(not g["answerable"] for g in gold.values())),
            "parsed": (counts["parsed"], len(gold)), "citations": (counts["resolved"], counts["citations"])}, status, counts["hit_cap"]


def restore(provenance, previous_step):
    if not previous_step:
        return {}
    receipts = [p for p in score.INPUT.rglob(RECEIPT.name) if score.read(p).get("provenance") == provenance]
    [location] = receipts
    previous = score.read(location)
    source = location.with_name(CHECKPOINT.name)
    rows = core.rows(source)
    score.require(previous["status"] == "checkpoint_ready" and score.sha(source) == previous["checkpoint_sha256"]
                  and previous["completed"] == len(rows) == previous_step, "verified previous publication")
    restored = {row["qid"]: row for row in rows}
    score.require(len(restored) == len(rows), "unique restored predictions")
    return restored


def generate(config, expected, tasks, baseline, adapter, rows, limit):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import set_seed

    require = score.require
    versions = expected["group_receipts"]["d2000"]["runtime"]
    require({name: importlib.metadata.version(name) for name in versions} == versions, "pinned runtime")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "Tesla T4", "baseline GPU")
    core.config = lambda: config
    model, tokenizer = core.load_model(infer.KEY)
    generation = copy.deepcopy(model.generation_config)
    generation.do_sample = True
    generation.temperature = 0.8
    generation.max_new_tokens = 700
    generation.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    effective, unused = model._prepare_generation_config(copy.deepcopy(generation))
    settings = effective.to_dict()
    for field in ("_from_model_config", "transformers_version"):
        settings.pop(field, None)
    require(not unused and settings == dict(expected["generation_config"], temperature=0.8),
            "only effective temperature differs")
    require(expected["seed"] == infer.SEED == 0, "same seed policy")
    tokenized = {}
    for qid, task in tasks.items():
        ids = core.token_ids(tokenizer, task["messages"], True)
        require(len(ids) == baseline[qid]["prompt_tokens"]
                and len(ids) + 700 <= config["evaluation"]["max_total_tokens"], "rendered frozen prompt token count")
        tokenized[qid] = ids
    require(set(rows) <= set(tasks), "published resume IDs")
    for qid, row in rows.items():
        require(row["task_id"] == qid + "/openbook" and row["prompt_tokens"] == len(tokenized[qid])
                and row["condition"] == "sft-rag" and row["model"] == MODEL, "resume row identity")
    count = 0
    failure = None
    deadline = time.monotonic() + 35 * 60
    with CHECKPOINT.open("w") as handle:
        for row in rows.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for qid, ids in tokenized.items():
            if qid in rows:
                continue
            if count >= limit or time.monotonic() > deadline:
                break
            try:
                x = torch.tensor([ids], device=model.device)
                set_seed(infer.SEED)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                with torch.inference_mode():
                    result = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                            generation_config=copy.deepcopy(generation))
                raw = tokenizer.decode(result[0, len(ids):], skip_special_tokens=True)
                row = {"task_id": qid + "/openbook", "qid": qid, "condition": "sft-rag", "model": MODEL,
                       "raw_answer": raw, **normalise_answer(raw, False), "seconds": time.monotonic() - start,
                       "prompt_tokens": len(ids), "output_tokens": len(result[0]) - len(ids),
                       "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            except Exception as error:
                failure = type(error).__name__
                break
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows[qid] = row
            count += 1
            if len(rows) % 10 == 0:
                print(json.dumps({"generated_or_restored": len(rows), "target": 76}), flush=True)
    prompt_hash = core.digest([[qid, ids] for qid, ids in tokenized.items()])
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    return settings, count, failure, prompt_hash, template_hash


def compare(before, after, gold, contexts, tasks, baseline, rows):
    old_metrics, old, old_caps = metrics(baseline, gold, contexts)
    new_metrics, new, new_caps = metrics(rows, gold, contexts)
    score.require(old_metrics == before and new_metrics == after, "readback metric checks")
    table = []
    for name, (n1, d1) in old_metrics.items():
        n2, d2 = new_metrics[name]
        table.append({"metric": name, "t05_numerator": n1, "t05_denominator": d1, "t05_percent": 100*n1/d1 if d1 else None,
                      "t08_numerator": n2, "t08_denominator": d2, "t08_percent": 100*n2/d2 if d2 else None,
                      "change_pp": 100*(n2/d2-n1/d1) if d1 and d2 else None})
    paired = {}
    states = ("refusal", "answer", "indeterminate")
    for answerable, name in ((True, "answerable"), (False, "unanswerable")):
        ids = [qid for qid, g in gold.items() if g["answerable"] == answerable]
        counts = collections.Counter((old[qid], new[qid]) for qid in ids)
        moves = {a + "_to_" + b: counts[a, b] for a, b in itertools.product(states, repeat=2)}
        attr = "false_refusals" if answerable else "correct_refusals"
        gained = sum(counts[a, "refusal"] for a in states if a != "refusal")
        lost = sum(counts["refusal", b] for b in states if b != "refusal")
        score.require(sum(moves.values()) == len(ids)
                      and new_metrics[attr][0] - old_metrics[attr][0] == gained - lost, "paired refusal reconciliation")
        paired[name] = {"questions": len(ids), **moves,
                        "indeterminate_t05": sum(old[qid] == "indeterminate" for qid in ids),
                        "indeterminate_t08": sum(new[qid] == "indeterminate" for qid in ids)}
    review = [qid for qid in tasks if (old[qid] == "refusal") != (new[qid] == "refusal")]
    output = []
    sections = []
    for qid in review:
        context = core.rag.format_context(contexts[qid]["chunks"])
        question = gold[qid]["question"]
        a, b = baseline[qid]["answer"], rows[qid]["answer"]
        output.append({"question_id": qid, "question": question, "retrieved_passages_in_prompt_order": context,
                       "response_t05": a, "response_t08": b, "status_t05": old[qid], "status_t08": new[qid],
                       "decisive_clause_present": "", "t05_substantive_answer_correct": "", "t05_substantive_answer_supported": "",
                       "t08_substantive_answer_correct": "", "t08_substantive_answer_supported": "", "notes": ""})
        sections.append(f'<section><h2>{escape(qid)} · {escape(old[qid])} → {escape(new[qid])}</h2>'
                        f'<p>{escape(question)}</p><details open><summary>Retrieved passages in prompt order</summary>'
                        f'<pre>{escape(context)}</pre></details><div class="pair"><div><h3>Temperature 0.5</h3><pre>{escape(a)}</pre>'
                        f'<label>Answer correct and supported<textarea></textarea></label></div>'
                        f'<div><h3>Temperature 0.8</h3><pre>{escape(b)}</pre><label>Answer correct and supported<textarea></textarea></label>'
                        f'</div></div><label>Decisive policy clause present<textarea></textarea></label></section>')
    review_dir = WORK / "private_review"
    review_dir.mkdir(exist_ok=True)
    if output:
        write_csv(review_dir / "review_annotations.csv", output)
    (review_dir / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>D2000 temperature evidence review</title>'
        '<style>body{font:16px system-ui;margin:2rem}section{border-top:1px solid #aaa;padding:1rem 0}'
        'pre{white-space:pre-wrap;font:inherit;background:#f4f5f7;padding:1rem}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}'
        'textarea{display:block;width:96%;min-height:3rem}@media(max-width:700px){.pair{display:block}}</style>'
        '<h1>Refusal changes · private evidence review</h1><p>Annotations are blank. Use the private CSV to save review decisions.</p>'
        + ("".join(sections) if sections else "<p>No refusal statuses changed.</p>"))
    score.require(len(review) == sum(v["refusal_to_answer"] + v["answer_to_refusal"] + v["refusal_to_indeterminate"]
                                    + v["indeterminate_to_refusal"] for v in paired.values()), "review coverage")
    write_csv(WORK / "temperature_comparison.csv", table)
    return table, paired, len(review), {"t05": old_caps, "t08": new_caps}


def run(expected_path, previous_step, limit):
    expected = score.read(Path(expected_path))
    receipt, root, gold, contexts, tasks, baseline = inputs(expected)
    before, _, _ = metrics(baseline, gold, contexts)
    score.require(before == BASE_EXPECTED, "baseline reproduction before inference")
    print(json.dumps({"baseline_verified": before}), flush=True)
    [train] = [p for p in score.INPUT.rglob("d2000_train_receipt.json")
               if score.read(p).get("adapter_sha256") == infer.D2000_ADAPTER]
    completed = score.read(train)
    score.require(completed["run_id"] == infer.RUN and completed["status"] == "ready_for_evaluation"
                  and completed["reload_passed"], "final adapter receipt")
    adapter = train.parent / completed["adapter_path"]
    score.require(score.sha(adapter / "adapter_model.safetensors") == infer.D2000_ADAPTER, "completed adapter digest")
    config = score.read(root / "config.json")
    score.require(config["models"][infer.KEY] == MODEL, "frozen model and tokenizer revision")
    provenance = {"adapter_sha256": infer.D2000_ADAPTER, "base_model": MODEL,
                  "baseline_prediction_sha256": receipt["group_receipts"]["d2000"]["prediction_sha256"],
                  "frozen_hashes": receipt["frozen_hashes"], "temperature": 0.8, "seed": 0}
    rows = restore(provenance, previous_step)
    settings, generated, failure, prompt_hash, template_hash = generate(config, receipt, tasks, baseline, adapter, rows, limit)
    result = {"status": "complete" if len(rows) == 76 else "checkpoint_ready", "completed": len(rows),
              "new_in_this_job": generated, "restored": previous_step, "missing": 76-len(rows), "failure": failure,
              "provenance": provenance, "checkpoint_sha256": score.sha(CHECKPOINT), "baseline_reproduced": before,
              "baseline_predictions_reused": 76, "effective_baseline_generation": receipt["generation_config"],
              "effective_generation": settings, "rendered_token_sequences_sha256": prompt_hash,
              "chat_template_sha256": template_hash, "baseline_prompt_token_counts_matched": 76,
              "scoring_code_sha256": {"abstention": score.sha(core.ROOT / "eval/abstention.py"),
                                      "citations": score.sha(core.ROOT / "src/rag.py")},
              "semantic_correctness": "unscored", "semantic_citation_support": "unscored",
              "protocol": "paired single seed; reset seed 0 before each question"}
    if len(rows) == 76:
        after, _, _ = metrics(rows, gold, contexts)
        table, paired, review, caps = compare(before, after, gold, contexts, tasks, baseline, rows)
        result.update(metrics=table, paired=paired, review_questions=review, output_cap_counts=caps)
    core.write_json(RECEIPT, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_receipt")
    parser.add_argument("--previous-step", type=int, default=0)
    parser.add_argument("--limit", type=int, default=76)
    try:
        args = parser.parse_args()
        run(args.baseline_receipt, args.previous_step, args.limit)
    except Exception as error:
        import traceback
        RECEIPT.write_text(json.dumps({"status": "failed", "error": type(error).__name__,
                                      "locations": [f"{Path(f.filename).name}:{f.lineno}"
                                                    for f in traceback.extract_tb(error.__traceback__)]}))
        raise SystemExit(1) from None
