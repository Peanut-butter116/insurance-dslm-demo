"""Blinded second scoring of saved response pairs in the private Kaggle runtime."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re

from cloud.d2000_evaluation import evidence_grade as original
from cloud.d2000_evaluation import temperature as t
from experiments import core
from scripts.run_semantic_judge import reference_package

STATE = original.STATE
WORK = original.WORK
RECEIPT = WORK / "shared_correctness_receipt.json"
ARMS = ("t05", "t08")
FULL = "fully_correct"
UNVERIFIABLE = "unverifiable"
SEED = 20261201
EVIDENCE_NOTE = """Identify the exact policy clause that determines how well the response answers the question.
Use this format on three lines:
R-number
A short verbatim quote from that passage
One sentence identifying the material clause, limit, condition or exclusion and how the response handles it.
If the marking guidance and applicable policy wording conflict, begin the third line with CONFLICT.
If the material fact remains ambiguous, begin the third line with AMBIGUOUS.
Where no applicable clause is available put NONE on the first two lines. Do not reconstruct wording."""
CONFLICT_PROMPT = """Check the marking guidance against the authoritative policy wording for the specific question.
A There is no identifiable material conflict for the applicable policy.
B The applicable policy clearly contradicts a material fact in the marking guidance.
C Which document, edition or policy terms apply is materially ambiguous or the necessary wording is missing.
D Other. An omitted caveat in the retrieved passages alone is not a conflict in this task.
Return only A, B, C or D."""


def require(condition, description):
    t.score.require(condition, description)


class ChunkedJudge(original.Judge):
    """Keep prefill and greedy evidence-note decoding within bounded activation batches."""

    def prefill(self, ids):
        from transformers import DynamicCache

        require(len(ids) + 96 <= self.model.config.max_position_embeddings, "judge context budget")
        cache = DynamicCache(config=self.model.config)
        for start in range(0, len(ids), 512):
            block = self.torch.tensor([ids[start:start + 512]], device=self.model.device)
            result = self.model(input_ids=block, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
        return result.logits[0, -1], cache

    def choose(self, prompt, labels):
        rendered, ids = self.tokens(prompt)
        candidates = [self.tok.encode(rendered + code, add_special_tokens=False) for code in "ABCD"]
        require(all(row[:-1] == ids for row in candidates), "four single-token choice codes")
        codes = [row[-1] for row in candidates]
        require(len(set(codes)) == 4, "distinct codes")
        with self.torch.inference_mode():
            final, _ = self.prefill(ids)
            probabilities = self.torch.softmax(final[codes].float(), dim=-1).tolist()
        best = max(range(4), key=probabilities.__getitem__)
        return labels[best], round(probabilities[best], 4)

    def note(self, prompt):
        _, ids = self.tokens(prompt)
        end = set(self.model.generation_config.eos_token_id
                  if isinstance(self.model.generation_config.eos_token_id, list)
                  else [self.model.generation_config.eos_token_id])
        answer = []
        with self.torch.inference_mode():
            final, cache = self.prefill(ids)
            for _ in range(80):
                token = int(final.argmax())
                if token in end:
                    break
                answer.append(token)
                block = self.torch.tensor([[token]], device=self.model.device)
                result = self.model(input_ids=block, past_key_values=cache, use_cache=True, logits_to_keep=1)
                final, cache = result.logits[0, -1], result.past_key_values
        return self.tok.decode(answer, skip_special_tokens=True).strip()


def previous_records():
    [ledger] = list(t.score.INPUT.rglob("paired_question_grades.csv"))
    [catchup] = list(t.score.INPUT.rglob("evidence_catch_up_receipt.json"))
    anchors = t.score.read(STATE / "review_pins.json")
    require(t.score.read(ledger.parent.parent / "evidence_grade_receipt.json") == anchors["original"], "original grade pin")
    require(t.score.read(catchup) == anchors["catchup"], "catch-up receipt pin")
    with ledger.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    old = {row["question_id"]: row for row in rows}
    require(len(rows) == len(old) == 76, "unique original grade IDs")
    return old


def original_grade(row, arm):
    return row[arm + "_correctness"]


def technical_error(row, arm):
    return "grading_error" in json.loads(row[arm + "_review_flags"])


def select(gold, states, old):
    require(set(gold) == set(old), "matching frozen and original grade IDs")
    eligible = {qid for qid in gold if gold[qid]["answerable"]}
    shared = {qid for qid in eligible if all(states[k][qid] == "answer" for k in ARMS)}
    added = {qid for qid in eligible if states["t05"][qid] == "refusal" and states["t08"][qid] == "answer"}
    require((len(eligible), len(shared), len(added)) == (67, 60, 5), "review populations")
    for qid in old:
        require(old[qid]["answerable"] == str(gold[qid]["answerable"]) and
                all(old[qid][k + "_response_kind"] == states[k][qid] for k in ARMS),
                "original row answerability and response state")
    missing = {qid for qid in old if any(technical_error(old[qid], k) for k in ARMS)}
    require(missing <= shared and all(sum(technical_error(r, k) for r in old.values()) == 5 for k in ARMS),
            "technical failure reconciliation")
    discordant = {qid for qid in shared if sum(original_grade(old[qid], k) == FULL for k in ARMS) == 1}
    return eligible, shared, added, missing, discordant


def blind(targets, predictions):
    """Build judge packets with independent pair order and an opaque key."""
    rng = random.Random(SEED)
    ids = sorted(targets)
    rng.shuffle(ids)
    packets, key = [], {}
    for i, qid in enumerate(ids, 1):
        arms = list(ARMS)
        rng.shuffle(arms)
        for j, arm in enumerate(arms, 1):
            blind_id = f"P{i:03d}-{j}"
            key[blind_id] = (qid, arm)
            packets.append((blind_id, qid, predictions[arm][qid]["answer"]))
    return packets, key


def fold(text):
    return " ".join(text.replace("’", "'").replace("“", '"').replace("”", '"').casefold().split())


def extract_note(raw, references):
    parts = raw.strip().splitlines()
    if len(parts) < 3:
        return "", "", raw.strip()
    passage_id, quoted, *reasons = parts
    match = re.search(r"\bR([1-9][0-9]*)\b", passage_id)
    rationale = " ".join(reasons).strip()
    if not match or (idx := int(match[1])) > len(references):
        return "", "", rationale
    quote = quoted.strip().strip("“”\"")
    if len(quote.split()) < 4 or fold(quote) not in fold(references[idx - 1]["text"]):
        return f"R{idx}", "", rationale
    return f"R{idx}", quote, rationale


def assess(judge, question, answer, refs, complete, retrieved):
    q, auth, passages = original.packet(question["question"], answer, question["gold_answer"],
                                        question["key_facts"], refs, retrieved, question["answerable"])
    result = {"correctness": UNVERIFIABLE, "support": "unavailable",
              "reference_id": "", "clause": "", "rationale": "", "flags": []}
    if complete:
        try:
            result["correctness"], _ = original.adjudicate_correctness(judge, q + auth)
            conflict, probability = judge.choose(q + auth + CONFLICT_PROMPT,
                                                ("none", "conflict", "ambiguity", "other"))
            if conflict in ("conflict", "ambiguity") and probability >= .65:
                result["flags"].append("reference_policy_" + conflict)
        except (judge.torch.OutOfMemoryError, ValueError) as error:
            result["flags"].append("correctness_runtime_" + type(error).__name__)
            judge.torch.cuda.empty_cache()
    else:
        result["flags"].append("applicable_reference_missing")
    if retrieved:
        try:
            result["support"], _ = judge.choose(q + passages + original.SUPPORT_PROMPT, original.SUPPORT)
        except (judge.torch.OutOfMemoryError, ValueError) as error:
            result["flags"].append("support_runtime_" + type(error).__name__)
            judge.torch.cuda.empty_cache()
    if refs:
        try:
            note = judge.note(q + auth + f"CORRECTNESS VERDICT: {result['correctness']}\n" + EVIDENCE_NOTE)
            result["reference_id"], result["clause"], result["rationale"] = extract_note(note, refs)
        except (judge.torch.OutOfMemoryError, ValueError) as error:
            result["flags"].append("clause_runtime_" + type(error).__name__)
            judge.torch.cuda.empty_cache()
    if result["rationale"].startswith(("CONFLICT", "AMBIGUOUS")):
        result["flags"].append("evidence_note_conflict_or_ambiguity")
    if not result["clause"]:
        result["flags"].append("decisive_clause_not_verified")
    if any(flag.startswith(("reference_policy_", "evidence_note_", "correctness_runtime_")) for flag in result["flags"]):
        result["correctness"] = UNVERIFIABLE
    if result["correctness"] == UNVERIFIABLE and not result["rationale"]:
        result["rationale"] = "A defensible material policy fact could not be established by this review."
    return result


def judge_packets(packets, gold, contexts, chunks):
    judge = ChunkedJudge(split_devices=True)
    original.calibrate(judge)
    calibration = t.score.read(WORK / "evidence_calibration.json")
    require(calibration["qualified_dimensions"]["correctness"] and
            calibration["qualified_dimensions"]["retrieval"], "fictional calibration")
    lock = STATE / "blinded_second_verdicts.jsonl"
    with lock.open("x") as handle:
        for index, (blind_id, qid, answer) in enumerate(packets, 1):
            retrieved = contexts[qid]["chunks"]
            refs, complete = reference_package(gold[qid], chunks, retrieved)
            verdict = assess(judge, gold[qid], answer, refs, complete, retrieved)
            handle.write(json.dumps({"blind_id": blind_id, **verdict}, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 5 == 0:
                print(json.dumps({"blind_assessments_saved": index, "total": len(packets)}), flush=True)
    return lock, calibration


def counts(population, results, states, support=False):
    confirmed = {arm: 0 for arm in ARMS}
    unresolved = {arm: 0 for arm in ARMS}
    pairs = Counter()
    minimum = maximum = 0
    for qid in population:
        pair = []
        for arm in ARMS:
            row = results[qid, arm]
            value = False
            if states[arm][qid] == "answer":
                grade, evidence = row["correctness"], row["support"]
                if support:
                    value = (False if grade in ("partially_correct", "incorrect") or
                             evidence in ("partly_supported", "unsupported") else
                             True if grade == FULL and evidence == "fully_supported" else None)
                else:
                    value = None if grade == UNVERIFIABLE else grade == FULL
            confirmed[arm] += value is True
            unresolved[arm] += value is None
            pair.append(value)
        before, after = pair
        if None in pair:
            pairs["unresolved"] += 1
        else:
            pairs[{(True, True): "both", (True, False): "only_05", (False, True): "only_08",
                   (False, False): "neither"}[before, after]] += 1
        minimum += int(after is True) - int(before is not False)
        maximum += int(after is not False) - int(before is True)
    net = confirmed["t08"] - confirmed["t05"]
    require(minimum <= net <= maximum and sum(pairs.values()) == len(population), "paired arithmetic")
    return {"n": len(population), "confirmed": confirmed, "unresolved": unresolved, "net": net,
            "net_range": [minimum, maximum],
            "pairs": {key: pairs[key] for key in ("both", "only_05", "only_08", "neither", "unresolved")}}


def adjudication_artifacts(gold, old, predictions, chunks, contexts, populations, states, key, lock, calibration):
    eligible, shared, added, missing, discordant = populations
    target = missing | discordant
    rows = core.rows(lock)
    require(len(rows) == len(key) and {row["blind_id"] for row in rows} == set(key), "all verdicts locked")
    second = {key[row["blind_id"]]: row for row in rows}
    results, audit, changed, examples, queue = {}, [], [], [], []
    support = lambda row, arm: row[arm + "_retrieval_support"]
    for qid in sorted(gold):
        rec = {"question_id": qid, "answerable": gold[qid]["answerable"],
               "selection_reason": ", ".join(label for group, label in ((missing, "technical_missing"),
                    (discordant, "original_full_credit_disagreement")) if qid in group)}
        retrieved = contexts[qid]["chunks"]
        refs, _ = reference_package(gold[qid], chunks, retrieved) if qid in target else ([], False)
        for arm in ARMS:
            previous = old[qid]
            new = second.get((qid, arm))
            prior_correct = original_grade(previous, arm)
            prior_support = support(previous, arm)
            results[qid, arm] = new or {"correctness": prior_correct, "support": prior_support}
            rec.update({arm + "_behaviour": states[arm][qid], arm + "_original_correctness": prior_correct,
                        arm + "_original_support": prior_support, arm + "_original_rationale": previous[arm + "_rationale"],
                        arm + "_original_error": technical_error(previous, arm),
                        arm + "_final_correctness": results[qid, arm]["correctness"],
                        arm + "_final_support": results[qid, arm]["support"]})
            for field in ("blind_id", "correctness", "support", "reference_id", "clause", "rationale", "flags"):
                rec[arm + "_second_" + field] = "" if new is None else new[field]
            if new and (prior_correct != new["correctness"] or prior_support != new["support"]):
                changed.append({"question_id": qid, "arm": arm, "original_correctness": prior_correct,
                                "revised_correctness": new["correctness"], "original_support": prior_support,
                                "revised_support": new["support"], "rationale": new["rationale"],
                                "policy_clause": new["clause"], "reference_id": new["reference_id"],
                                "flags": new["flags"]})
        if qid in target:
            pair = [second[qid, arm] for arm in ARMS]
            if any(row["correctness"] == UNVERIFIABLE or row["flags"] for row in pair):
                priority = min(
                    0 if any(flag.startswith(("reference_policy_", "evidence_note_")) for flag in row["flags"]) else
                    1 if row["correctness"] == UNVERIFIABLE else 2
                    for row in pair
                )
                queue.append((priority, {
                    "question_id": qid, "question": gold[qid]["question"], "reference_answer": gold[qid]["gold_answer"],
                    "issue": "Resolve applicable wording and full correctness for both answers.",
                    "policy_excerpts": [dict(reference_id=f"R{i}", **ref) for i, ref in enumerate(refs, 1)],
                    "t05": pair[0], "t08": pair[1],
                    "answer_05": predictions["t05"][qid]["answer"], "answer_08": predictions["t08"][qid]["answer"]}))
            if (sum(row["correctness"] == FULL for row in pair) == 1 and
                all(row["correctness"] != UNVERIFIABLE and row["clause"] for row in pair)):
                examples.append({"question_id": qid, "question": gold[qid]["question"], "review": pair,
                                 "answer_05": predictions["t05"][qid]["answer"],
                                 "answer_08": predictions["t08"][qid]["answer"]})
        audit.append(rec)
    details = WORK / "private_correctness_review"
    details.mkdir()
    t.write_csv(details / "paired_question_audit.csv",
                [{name: json.dumps(cell, ensure_ascii=False) if isinstance(cell, list) else cell
                  for name, cell in row.items()} for row in audit])
    t.write_csv(details / "changed_verdicts.csv",
                [{**row, "flags": ", ".join(row["flags"])} for row in changed],
                ["question_id", "arm", "original_correctness", "revised_correctness", "original_support",
                 "revised_support", "rationale", "policy_clause", "reference_id", "flags"])
    shortlist = [item for _, item in sorted(queue, key=lambda pair: (pair[0], pair[1]["question_id"]))[:10]]
    core.write_json(details / "sijia_review_queue.json", shortlist)
    core.write_json(details / "review_examples.json", examples[:2])
    initial = {arm: sum(original_grade(old[qid], arm) == FULL for qid in shared) for arm in ARMS}
    receipt = {"status": "complete", "questions": len(gold), "answerable": len(eligible),
               "shared": len(shared), "only_t08": len(added), "technical_missing_before": {arm: 5 for arm in ARMS},
               "distinct_technical_affected": len(missing), "discordant_before": len(discordant),
               "shared_full_before": initial, "selected_questions": len(target), "selected_responses": len(second),
               "judge": original.MODEL, "judge_revision": original.REVISION, "method": "second automated review",
               "calibration": {"passed": calibration["passed"], "total": calibration["total"]},
               "blinding_seed": SEED, "blinded_verdicts_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
               "shared_correctness": counts(shared, results, states),
               "all_correctness": counts(eligible, results, states),
               "added_correctness": counts(added, results, states),
               "shared_correct_and_supported": counts(shared, results, states, support=True),
               "all_correct_and_supported": counts(eligible, results, states, support=True),
               "changed_assessments": len(changed), "examples": min(2, len(examples)),
               "manual_queue_questions": len(shortlist), "manual_candidates": len(queue),
               "second_runtime_errors": dict(Counter(flag for v in second.values() for flag in v["flags"] if "runtime_" in flag))}
    core.write_json(RECEIPT, receipt)
    return receipt


def main():
    gold, contexts, a, b, ast, bst, chunks = original.frozen()
    old = previous_records()
    predictions = {"t05": a, "t08": b}
    states = {"t05": ast, "t08": bst}
    populations = select(gold, states, old)
    _, _, _, missing, discordant = populations
    packets, key = blind(missing | discordant, predictions)
    print(json.dumps({"selected_review_questions": len(key) // 2, "distinct_technical_affected": len(missing)}),
          flush=True)
    lock, calibration = judge_packets(packets, gold, contexts, chunks)
    adjudication_artifacts(gold, old, predictions, chunks, contexts, populations, states, key, lock, calibration)


if __name__ == "__main__":
    main()
