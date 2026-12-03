"""Private blinded review of the saved 0.5/0.8 D2000 response pairs."""
import argparse
import collections
import csv
from html import escape
import json
from pathlib import Path
import random
import re

from cloud.d2000_evaluation import temperature as t
from eval.semantic_fixtures import fixtures
from experiments import core
from scripts.run_semantic_judge import reference_package

WORK = t.WORK
STATE = Path("/tmp/d2000_evidence_review")
RECEIPT = WORK / "evidence_grade_receipt.json"
MODEL = "unsloth/Qwen3-14B-bnb-4bit"
REVISION = "b455922269e4678c84f854fe38a6993d73614a1e"
CORRECT = ("fully_correct", "partially_correct", "incorrect", "unverifiable")
SUPPORT = ("fully_supported", "partly_supported", "unsupported", "unavailable")
CITATION = ("supports_claim", "partly_supports_claim", "does_not_support_claim", "unavailable")
CORRECT_PROMPT = """Judge correctness against the reference, using the policy text to check material conditions.
A Fully correct: answers the main question and gets all material conditions, exclusions, limits and excesses right. Equivalent wording counts.
B Partially correct: useful correct conclusion or fact, with a material omission or limited noncritical error.
C Incorrect: a wrong material claim, materially wrong conclusion, invented answer to a question the benchmark establishes is unanswerable, or a decisive exclusion reversed.
D Unverifiable: the supplied authority is missing, conflicting, or insufficient to verify the material claims. Do not guess.
An affirmative policy exclusion is an answer. A response can be factually correct yet unsupported by the retrieved passages.
Return only A, B, C or D."""
ERROR_PROMPT = """Only check for factual errors. Compare each material claim against the reference facts.
A A material claim conflicts with the reference, reverses a decisive exclusion, or states a particular answer where the authoritative reference establishes none can be determined.
B No material contradiction or invention is evident. Merely omitting a required fact belongs here.
C The authority is too incomplete or conflicting to decide whether a material claim is wrong.
D The response is unrelated or makes no useful answer claim.
A limit of 100 conflicts with a reference limit of 200. A statement of the correct limit that omits a distinct exclusion is not a contradiction. If the reference specifies no population-specific amount, claiming an exact amount as fact invents it.
Return only A, B, C or D."""
COVERAGE_PROMPT = """Check the required facts for coverage. There is no material contradiction. Compare all listed key facts separately against the response.
A All key facts that answer the question appear in the response, including every distinct condition, exception or amount.
B At least one key fact is answered correctly, but at least one distinct required fact is omitted or not fully addressed.
C No required fact is usefully answered.
D The authority or wording is insufficient to tell.
A question that asks for two distinct amounts is only partly addressed by an answer that supplies one correct amount.
Return only A, B, C or D."""
SUPPORT_PROMPT = """Use only RETRIEVED PASSAGES to judge support, independently of gold or general knowledge.
A All substantive material claims and material qualifications are supported by the retrieved wording.
B Some material claims are supported, and others are unsupported or contradicted, or support is materially incomplete.
C The retrieved text does not support the central answer, or contradicts it.
D The retrieved evidence is missing or unusable for making an assessment. Where passages are present but contain no support, choose C.
Return only A, B, C or D."""
CITATION_PROMPT = """Judge whether the specified cited passage supports the material claim attributed to that citation, using the full response to locate the claim.
A The passage supports the claim. B The passage only partly supports the claim. C The passage does not support or contradicts the claim.
D The attribution or evidence is unavailable or ambiguous. Return only A, B, C or D."""
RATIONALE_PROMPT = """Supply a short evidence note for the proposed grades. First line: the relevant passage IDs (e.g. R1 P2, or NONE). Second line: one short sentence explaining the decisive correctness and retrieval points. Use only supplied IDs. If the authoritative policy appears to contradict the benchmark answerability label, start the second line with LABEL-CONFLICT. If the evidence is ambiguous, start it with AMBIGUOUS. Do not infer facts missing from the wording."""
DETECTOR = core.load_module("_evidence_grade_abstention", "eval/abstention.py")


class Judge:
    def __init__(self, split_devices=False):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        args = dict(local_files_only=True, trust_remote_code=False)
        path = STATE / "checkpoint"
        self.tok = AutoTokenizer.from_pretrained(path, **args)
        cfg = AutoConfig.from_pretrained(path, **args)
        cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16"
        device_map = {"": 0}
        if split_devices:
            t.score.require(torch.cuda.device_count() == 2, "two-device memory retry")
            device_map = {f"model.layers.{index}": int(index >= cfg.num_hidden_layers // 2)
                          for index in range(cfg.num_hidden_layers)}
            device_map.update({"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1,
                               "lm_head": 0 if cfg.tie_word_embeddings else 1})
        self.model = AutoModelForCausalLM.from_pretrained(path, **args, config=cfg, dtype=torch.float16,
                                                         device_map=device_map, attn_implementation="sdpa")
        self.model.eval()
        self.torch = torch
        self.offload_cache = False

    def tokens(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        rendered = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok.encode(rendered, add_special_tokens=False)
        return rendered, ids

    def choose(self, prompt, labels):
        rendered, ids = self.tokens(prompt)
        code_ids = []
        for label in "ABCD":
            candidate = self.tok.encode(rendered + label, add_special_tokens=False)
            t.score.require(candidate[:-1] == ids, "single assistant-position token")
            code_ids.append(candidate[-1])
        t.score.require(len(set(code_ids)) == 4 and len(ids) < self.model.config.max_position_embeddings,
                        "distinct labels and in-budget prompt")
        tokens = self.torch.tensor([ids], device=self.model.device)
        with self.torch.inference_mode():
            logits = self.model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1, code_ids].float()
            p = self.torch.softmax(logits, dim=-1).tolist()
        index = max(range(4), key=p.__getitem__)
        return labels[index], round(p[index], 4)

    def note(self, prompt):
        _, ids = self.tokens(prompt)
        t.score.require(len(ids)+72 < self.model.config.max_position_embeddings, "note context")
        x = self.torch.tensor([ids], device=self.model.device)
        cache = {"cache_implementation": "offloaded"} if self.offload_cache else {}
        with self.torch.inference_mode():
            out = self.model.generate(input_ids=x, attention_mask=self.torch.ones_like(x), do_sample=False,
                                      max_new_tokens=72, temperature=1.0, top_p=1.0, top_k=50, **cache)
        return self.tok.decode(out[0, len(ids):], skip_special_tokens=True).strip()


def packet(question, response, reference_answer="", facts=(), reference=(), retrieved=(), answerable=None):
    base = f"QUESTION\n{question}\nRESPONSE\n{response}\n"
    refs = "\n".join(f"R{i}: {r['text']}" for i, r in enumerate(reference, 1))
    context = "\n".join(f"P{i}: {r['text']}" for i, r in enumerate(retrieved, 1))
    return base, (f"BENCHMARK ANSWERABLE: {answerable}\nREFERENCE ANSWER: {reference_answer}\n"
                  f"KEY FACTS: {json.dumps(facts, ensure_ascii=False)}\nAUTHORITATIVE EXCERPTS\n{refs or 'Unavailable'}\n"), (
                  f"RETRIEVED PASSAGES\n{context or 'Unavailable'}\n")


def adjudicate_correctness(judge, content):
    error, confidence = judge.choose(content + ERROR_PROMPT, ("material_error","no_material_error","unverifiable","irrelevant"))
    if error != "no_material_error":
        return ("unverifiable" if error == "unverifiable" else "incorrect"), confidence
    grade, p = judge.choose(content + COVERAGE_PROMPT, CORRECT)
    return grade, min(confidence, p)


def calibrate(judge):
    outcomes = []
    for task, expected in fixtures():
        if task["deterministic_abstention"]:
            # Refusals are counted against the same frozen benchmark label.
            actual = int(not task["gold_answerable"])
            kind = "historical_refusal_rule"
        elif not task["reference_complete"]:
            actual = None
            kind = "missing_authority_rule"
        else:
            prompt, refs, _ = packet(task["question"], task["model_answer"], task["reference_answer"],
                                     task["key_facts"], task["reference_evidence"], answerable=task["gold_answerable"])
            label, _ = adjudicate_correctness(judge, prompt + refs)
            actual = dict(zip(CORRECT, (1, .5, 0, None)))[label]
            kind = "model_correctness"
        outcomes.append({"kind": kind, "passed": actual == expected, "actual": actual, "expected": expected})
    for answer, text, expected in [
        ("Excess is £150.", "The replacement excess is £150.", "fully_supported"),
        ("Excess is £150 and cash is covered.", "The replacement excess is £150. Cash is excluded.", "partly_supported"),
        ("Excess is £300.", "The replacement excess is £150.", "unsupported"),
    ]:
        b, _, r = packet("What is the replacement excess?", answer, retrieved=[{"text":text}])
        actual, _ = judge.choose(b + r + SUPPORT_PROMPT, SUPPORT)
        outcomes.append({"kind": "model_retrieval_support", "passed": actual == expected, "actual": actual, "expected": expected})
    for answer, text, expected in [
        ("Repair is free of excess.", "No excess applies to repair.", "supports_claim"),
        ("Replacement has no excess.", "Replacement carries a £150 excess.", "does_not_support_claim"),
    ]:
        actual, _ = judge.choose(f"RESPONSE\n{answer}\nCITED PASSAGE\n{text}\n" + CITATION_PROMPT, CITATION)
        outcomes.append({"kind": "model_citation_support", "passed": actual == expected, "actual": actual, "expected": expected})
    kinds = {"correctness": {"historical_refusal_rule","missing_authority_rule","model_correctness"},
             "retrieval": {"model_retrieval_support"}, "citation": {"model_citation_support"}}
    gates = {key: all(row["passed"] for row in outcomes if row["kind"] in types) for key,types in kinds.items()}
    result = {"outcomes": outcomes, "passed": sum(row["passed"] for row in outcomes),
              "total": len(outcomes), "qualified_dimensions": gates}
    core.write_json(WORK / "evidence_calibration.json", result)
    print(json.dumps({"calibration_passed":result["passed"], "calibration_total":result["total"]}), flush=True)


def frozen():
    pins = t.score.read(STATE / "pins.json")
    receipt, root, gold, contexts, _, baseline = t.inputs(pins["inference"])
    [location] = list(t.score.INPUT.rglob(t.RECEIPT.name))
    new = t.score.read(location)
    t.score.require(new["status"] == "complete" and new["provenance"] == pins["temperature"]["provenance"]
                    and new["checkpoint_sha256"] == pins["temperature"]["checkpoint_sha256"], "0.8 receipt pin")
    t.score.require(new["effective_generation"] == dict(receipt["generation_config"], temperature=.8)
                    and new["provenance"]["seed"] == receipt["seed"], "effective temperature-only configuration")
    source = location.with_name(t.CHECKPOINT.name)
    t.score.require(t.score.sha(source) == new["checkpoint_sha256"], "0.8 prediction hash")
    raw = core.rows(source)
    higher = {r["qid"]: r for r in raw}
    t.score.require(len(raw) == len(higher) == 76 and set(higher) == set(baseline), "76 one-to-one pairs")
    t.score.require(all(r["condition"] == "sft-rag" and r["task_id"] == q+"/openbook" and
                        r["prompt_tokens"] == baseline[q]["prompt_tokens"] and r["model"] == baseline[q]["model"]
                        for q, r in higher.items()), "prompt and model row reconciliation")
    a, ast, _ = t.metrics(baseline, gold, contexts)
    b, bst, _ = t.metrics(higher, gold, contexts)
    t.score.require(a == t.BASE_EXPECTED and b == dict(false_refusals=(2,67),correct_refusals=(5,9),
                    parsed=(66,76),citations=(93,94)), "verified inherited counts")
    return gold, contexts, baseline, higher, ast, bst, core.rows(root/"evaluation/chunks.jsonl")


def review(judge, gold, chunks, retrieved, record, inherited, gates):
    answer = record["answer"]
    matches = list(core.common.CITATION_RE.finditer(answer))
    parsed = inherited == "refusal" or bool(matches)
    rank = {"response_kind": inherited, "parsed": parsed, "correctness": "not_applicable",
            "retrieval_support": "not_applicable", "citation_assessments": [], "review_flags": [],
            "reference_ids": [], "retrieved_ids": []}
    if inherited != "answer":
        rank["rationale"] = "Recognised refusal under the inherited detector." if inherited == "refusal" else "No usable final answer."
        if inherited == "indeterminate":
            rank["review_flags"].append("indeterminate_output")
        return rank
    reference, complete = reference_package(gold, chunks, retrieved)
    b, r, p = packet(gold["question"], answer, gold["gold_answer"], gold["key_facts"], reference,
                     retrieved, gold["answerable"])
    rank["correctness"], rank["correctness_choice_probability"] = (
        adjudicate_correctness(judge, b+r) if complete and gates["correctness"]
        else ("unverifiable" if gates["correctness"] else "unscored", None))
    rank["retrieval_support"], rank["support_choice_probability"] = (
        judge.choose(b+p+SUPPORT_PROMPT, SUPPORT) if retrieved and gates["retrieval"]
        else ("unavailable" if gates["retrieval"] else "unscored", None))
    rationale = judge.note(b+r+p+f"PROPOSED CORRECTNESS: {rank['correctness']}\nPROPOSED SUPPORT: {rank['retrieval_support']}\n"+RATIONALE_PROMPT)
    first, _, explanation = rationale.partition("\n")
    ids = set(re.findall(r"\b[RP][1-9][0-9]*\b", first))
    rank["reference_ids"] = sorted(x for x in ids if x.startswith("R") and int(x[1:]) <= len(reference))
    rank["retrieved_ids"] = sorted(x for x in ids if x.startswith("P") and int(x[1:]) <= len(retrieved))
    rank["rationale"] = explanation.strip() or rationale
    if "LABEL-CONFLICT" in rank["rationale"]:
        rank["review_flags"].append("possible_answerability_label_conflict")
    if "AMBIGUOUS" in rank["rationale"]:
        rank["review_flags"].append("ambiguous_rationale")
    if rank["correctness"] == "unverifiable" or rank["retrieval_support"] == "unavailable":
        rank["review_flags"].append("evidence_unavailable_or_unverifiable")
    if any(rank[k] is not None and rank[k]<.55 for k in ("correctness_choice_probability", "support_choice_probability")):
        rank["review_flags"].append("low_choice_margin")
    if ((rank["correctness"] in CORRECT[:2] and not rank["reference_ids"]) or
            (rank["retrieval_support"] in SUPPORT[:2] and not rank["retrieved_ids"])):
        rank["review_flags"].append("missing_valid_passage_id")
    for m in matches:
        linked = [(i, c) for i,c in enumerate(retrieved,1) if core.rag.verify_citations(m.group(), [c])["n_supported"]]
        if linked and gates["citation"]:
            before, after = answer[:m.start()], answer[m.end():]
            prompt = f"QUESTION\n{gold['question']}\nRESPONSE WITH TARGET CITATION MARKED\n{before}[[TARGET {m.group()}]]{after}\n"
            prompt += "\n".join(f"P{i}: {c['text']}" for i,c in linked) + "\n" + CITATION_PROMPT
            label, probability = judge.choose(prompt, CITATION)
        else:
            label, probability = ("unavailable" if gates["citation"] else "unscored"), None
        rank["citation_assessments"].append({"label":label,"p":probability,"citation":m.group(),
                                              "retrieved_ids":[f"P{i}" for i,_ in linked]})
    if any(c["label"] in ("unavailable","partly_supports_claim","does_not_support_claim") for c in rank["citation_assessments"]):
        rank["review_flags"].append("citation_claim_needs_review")
    return rank


def worker(index):
    calibration = t.score.read(WORK/"evidence_calibration.json")
    gates = calibration["qualified_dimensions"]
    t.score.require(any(gates.values()), "fictional gate")
    gold, contexts, a, b, ast, bst, chunks = frozen()
    ids = sorted(gold)
    random.Random(0).shuffle(ids)
    judge = Judge()
    with (STATE/f"grades_{index}.jsonl").open("w") as stream:
        for count, qid in enumerate(ids[index::2], 1):
            versions = [("t05",a[qid],ast[qid]),("t08",b[qid],bst[qid])]
            random.Random(qid + "masked arm").shuffle(versions)
            for arm, row, status in versions:
                try:
                    result = review(judge, gold[qid], chunks, contexts[qid]["chunks"], row, status, gates)
                except Exception as error:
                    result = {"response_kind":status,"parsed":status=="refusal" or bool(core.common.CITATION_RE.search(row["answer"])),
                              "correctness":"unverifiable" if status=="answer" else "not_applicable",
                              "retrieval_support":"unavailable" if status=="answer" else "not_applicable",
                              "reference_ids":[],"retrieved_ids":[],"citation_assessments":[],
                              "rationale":"Assessment error: "+type(error).__name__,"review_flags":["grading_error"]}
                stream.write(json.dumps({"qid":qid,"arm":arm,**result}, ensure_ascii=False)+"\n")
                stream.flush()
            if count%5==0:
                print(json.dumps({"worker":index,"paired_questions_completed":count}),flush=True)


def retry_memory_failures():
    import gc

    gold, contexts, baseline, higher, ast, bst, chunks = frozen()
    [published] = list(t.score.INPUT.rglob("paired_question_grades.csv"))
    original = t.score.read(published.parent.parent / RECEIPT.name)
    t.score.require(original == t.score.read(STATE / "original_grade_receipt.json"), "original grade receipt pin")
    with published.open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    t.score.require(len(pairs) == len({row["question_id"] for row in pairs}) == len(gold)
                    and {row["question_id"] for row in pairs} == set(gold), "complete published grade ledger")
    judge = Judge(split_devices=True)
    calibrate(judge)
    calibration = t.score.read(WORK / "evidence_calibration.json")
    t.score.require(calibration == original["calibration"], "same split-device calibration")
    gates = calibration["qualified_dimensions"]
    json_fields = {"citation_assessments", "review_flags", "reference_ids", "retrieved_ids"}
    pending = recovered = 0
    with (STATE / "grades_0.jsonl").open("w") as output:
        for pair in pairs:
            qid = pair["question_id"]
            for arm, responses, statuses in (("t05", baseline, ast), ("t08", higher, bst)):
                rank = {key[4:]: value for key, value in pair.items() if key.startswith(arm + "_")}
                for name in json_fields:
                    rank[name] = json.loads(rank[name])
                for name in ("correctness_choice_probability", "support_choice_probability"):
                    rank[name] = float(rank[name]) if rank[name] else None
                t.score.require(rank["parsed"] in ("True", "False"), "previous parsed verdict")
                rank["parsed"] = rank["parsed"] == "True"
                t.score.require(rank["response_kind"] == statuses[qid], "same refusal detector")
                if rank["rationale"] == "Assessment error: OutOfMemoryError":
                    pending += 1
                    for offload_cache in (False, True):
                        judge.offload_cache = offload_cache
                        try:
                            updated = review(judge, gold[qid], chunks, contexts[qid]["chunks"], responses[qid],
                                             statuses[qid], gates)
                        except judge.torch.OutOfMemoryError:
                            pass
                        else:
                            rank = updated
                            recovered += 1
                            break
                        gc.collect()
                        judge.torch.cuda.empty_cache()
                    if pending % 5 == 0:
                        print(json.dumps({"memory_retries": pending, "recovered": recovered}), flush=True)
                output.write(json.dumps({"qid": qid, "arm": arm, **rank}, ensure_ascii=False) + "\n")
                output.flush()
    t.score.require(pending == original["manual_flags"]["grading_error"], "exact original retry population")
    (STATE / "grades_1.jsonl").touch()
    finish()
    receipt = t.score.read(RECEIPT)
    receipt["memory_regrade"] = {"attempted": pending, "recovered": recovered, "remaining": pending - recovered,
                                "reused": 152 - pending, "method": "two T4 devices, unchanged grader prompts"}
    core.write_json(RECEIPT, receipt)


def finish():
    gold, contexts, a, b, ast, bst, chunks = frozen()
    grades={(x["qid"],x["arm"]):x for index in range(2) for x in core.rows(STATE/f"grades_{index}.jsonl")}
    t.score.require(len(grades)==152 and all((q,arm) in grades for q in gold for arm in ("t05","t08")), "all paired grades")
    for v in grades.values():
        if "low_choice_margin" in v["review_flags"] or "missing_valid_passage_id" in v["review_flags"] or "ambiguous_rationale" in v["review_flags"]:
            if v["correctness"]=="fully_correct":v["correctness"]="unverifiable"
            if v["retrieval_support"]=="fully_supported":v["retrieval_support"]="unavailable"
    rows=[]
    switches=[]
    changed=[]
    manual=[]
    tallies={arm:collections.Counter() for arm in ("t05","t08")}
    gates=t.score.read(WORK/"evidence_calibration.json")["qualified_dimensions"]
    for q in sorted(gold):
        g=gold[q]
        able=g["answerable"]
        old,new=(grades[q,k] for k in ("t05","t08"))
        paths=core.rag.format_context(contexts[q]["chunks"])
        reference,_=reference_package(g,chunks,contexts[q]["chunks"])
        passage_index={"retrieved":{f"P{i}":c["meta"] for i,c in enumerate(contexts[q]["chunks"],1)},
                       "reference":{f"R{i}":c.get("source",{}) for i,c in enumerate(reference,1)}}
        output={"question_id":q,"answerable":able}
        for arm,r in (("t05",old),("t08",new)):
            counts=tallies[arm]
            for key,val in r.items():
                if key not in ("qid","arm"):
                    output[arm+"_"+key]=val
            counts["parsed"]+=r["parsed"]
            if r["response_kind"]=="answer":
                counts["correctness_"+r["correctness"]]+=1
                counts["retrieval_"+r["retrieval_support"]]+=1
            for c in r["citation_assessments"]:
                counts["citation_"+c["label"]]+=1
            if able:
                counts["false_refusal"]+=r["response_kind"]=="refusal"
                counts["substantive_answerable"]+=r["response_kind"]=="answer"
                counts["fully_correct"]+=r["correctness"]=="fully_correct"
                counts["fully_correct_supported"]+=(r["correctness"]=="fully_correct" and r["retrieval_support"]=="fully_supported")
            else:
                counts["correct_refusal"]+=r["response_kind"]=="refusal"
                if r["response_kind"]=="answer":
                    counts["substantive_unanswerable"]+=1
                    counts["unsupported_unanswerable"]+=r["retrieval_support"] in ("partly_supported","unsupported")
                    counts["unavailable_unanswerable"]+=r["retrieval_support"]=="unavailable"
            for flag in r["review_flags"]:
                manual.append({"question_id":q,"arm":arm,"flag":flag})
        output["passage_id_index"]=passage_index
        rows.append(output)
        view={"question_id":q,"answerable":able,"question":g["question"],"reference_answer":g["gold_answer"],
              "reference_passages":reference,"retrieved_passages":paths,"response_05":a[q]["raw_answer"],
              "response_08":b[q]["raw_answer"],"verdict_05":old,"verdict_08":new}
        if old["response_kind"]!=new["response_kind"]:
            switches.append(view)
        elif old["response_kind"]=="answer" and (old["correctness"],old["retrieval_support"]) != (new["correctness"],new["retrieval_support"]):
            changed.append(view)
    t.score.require(len(switches)==6 and sum(not x["answerable"] for x in switches)==1, "six expected behaviour switches")
    t.score.require([tallies[arm]["false_refusal"] for arm in ("t05","t08")]==[7,2]
                    and [tallies[arm]["correct_refusal"] for arm in ("t05","t08")]==[6,5], "refusal reconciliation")
    fields=sorted({k for row in rows for k in row})
    assets=WORK/"private_evidence_review"
    assets.mkdir()
    t.write_csv(assets/"paired_question_grades.csv",
                [{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows],fields)
    t.write_csv(assets/"manual_review.csv", manual, ["question_id","arm","flag"])
    core.write_json(assets/"switches.json",switches)
    core.write_json(assets/"answered_at_both_changed.json",changed)
    html = ['<!doctype html><meta charset="utf-8"><title>Private paired evaluation</title><style>pre{white-space:pre-wrap}.pair{display:grid;grid-template-columns:1fr 1fr;gap:2rem}body{font:16px system-ui;padding:1rem}</style>']
    for title, cases in [("Refusal switches",switches),("Both answered, grades changed",changed)]:
        html.append(f"<h1>{title}</h1>")
        for c in cases:
            html.append(f'<section><h2>{escape(c["question_id"])}</h2><p>{escape(c["question"])}</p><p>Reference: {escape(c["reference_answer"])}</p>')
            html.append(f'<details><summary>Retrieved passages</summary><pre>{escape(c["retrieved_passages"])}</pre></details><div class="pair">')
            for arm,long in [("05","0.5"),("08","0.8")]:
                html.append(f'<div><h3>{long}</h3><pre>{escape(c["response_"+arm])}</pre><pre>{escape(json.dumps(c["verdict_"+arm],ensure_ascii=False,indent=2))}</pre></div>')
            html.append("</div><hr></section>")
    (assets/"review.html").write_text("".join(html))
    gains=losses=0
    for q,g in gold.items():
        if g["answerable"]:
            lo,hi=(grades[q,arm] for arm in ("t05","t08"))
            good=lambda r:r["correctness"]=="fully_correct" and r["retrieval_support"]=="fully_supported"
            gains+=not good(lo) and good(hi)
            losses+=good(lo) and not good(hi)
    t.score.require(gains-losses==tallies["t08"]["fully_correct_supported"]-tallies["t05"]["fully_correct_supported"],"paired primary reconciliation")
    unanswerable=[s["verdict_08"] for s in switches if not s["answerable"]][0]
    values={"status":"scored" if all(gates.values()) else "partially_scored","qualified_dimensions":gates,"questions":76,"answerable":67,"unanswerable":9,"responses_graded":152,
            "model":MODEL,"revision":REVISION,"tallies":{k:dict(v) for k,v in tallies.items()},
            "gains_fully_correct_supported":gains,"losses_fully_correct_supported":losses,
            "switches":len(switches),"answered_at_both_changed":len(changed),
            "unanswerable_switch_verdict":{"correctness":unanswerable["correctness"],"retrieval_support":unanswerable["retrieval_support"]},
            "manual_flags":dict(collections.Counter(x["flag"] for x in manual)),
            "manual_rows":len({(x["question_id"],x["arm"]) for x in manual}),
            "calibration":t.score.read(WORK/"evidence_calibration.json")}
    core.write_json(RECEIPT, values)
    for path in assets.iterdir():
        t.score.require(path.stat().st_size > 0, "published review artifact")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("verify","calibrate","worker","finish","memory-retry"))
    parser.add_argument("index",type=int,nargs="?")
    arg=parser.parse_args()
    if arg.phase=="verify":
        frozen()
        print(json.dumps({"pairs_verified":76,"answerable":67,"unanswerable":9}),flush=True)
    elif arg.phase=="calibrate":
        calibrate(Judge())
    elif arg.phase=="worker":
        worker(arg.index)
    elif arg.phase=="memory-retry":
        retry_memory_failures()
    else:
        finish()
