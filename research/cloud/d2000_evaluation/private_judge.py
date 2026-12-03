"""Run an independently calibrated judge on the private evaluation mount."""
import argparse
import copy
import json
from pathlib import Path
import random
import re
import time

from cloud.d1000 import judging, judge_recovery
from cloud.d2000_evaluation import score
from eval.semantic_fixtures import fixtures
from experiments import core

MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
REVISION = "bdd404162d94997f390efbfa660eb3f21cbbc81d"
DIRECT = dict(do_sample=False, max_new_tokens=1536, json_constrained=True)
PROFILES = {"schema_constrained": DIRECT}
CALIBRATION = score.WORK / "private_calibration_receipt.json"
STATUS = score.WORK / "d2000_private_judge_receipt.json"
STATE = Path("/tmp/d2000_private_judge")
SEED = 0
SCORING_SECONDS = 2 * 3600 + 25 * 60


class Validator:
    @staticmethod
    def parse_json_content(content):
        text = content.strip()
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()

        def unique(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("Duplicate JSON key")
                result[key] = value
            return result

        def finite(_):
            raise ValueError("Non-finite JSON constant")

        return json.loads(text, object_pairs_hook=unique, parse_constant=finite)

    @staticmethod
    def validate_answer(value, schema):
        import jsonschema
        jsonschema.validate(value, schema)


def json_tokenizer_data(tokenizer):
    from lmformatenforcer import TokenEnforcerTokenizerData

    digits = tokenizer.encode("0", add_special_tokens=False)
    zero = digits[-1]
    specials = set(tokenizer.all_special_ids)
    regular = []
    for token in range(len(tokenizer)):
        if token not in specials:
            suffix = tokenizer.decode([zero, token])[1:]
            standalone = tokenizer.decode([token])
            regular.append((token, suffix, len(suffix) > len(standalone)))
    return TokenEnforcerTokenizerData(
        regular, lambda ids: tokenizer.decode(ids).rstrip("\ufffd"),
        tokenizer.eos_token_id, False, len(tokenizer))


class Judge:
    def __init__(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        score.require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "Tesla T4",
                      "private T4 runtime")
        start = time.monotonic()
        args = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)
        location = STATE / "checkpoint"
        self.tokenizer = AutoTokenizer.from_pretrained(location, **args)
        config = AutoConfig.from_pretrained(location, **args)
        config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
        self.model = AutoModelForCausalLM.from_pretrained(location, **args, config=config, dtype=torch.float16,
                                                         device_map={"": 0}, attn_implementation="sdpa")
        self.model.eval()
        self.decoder = json_tokenizer_data(self.tokenizer)
        score.require(getattr(self.model, "is_loaded_in_4bit", False), "pinned quantized judge")
        self.load_seconds = time.monotonic() - start

    def complete(self, task, profile):
        import torch
        from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser, TokenEnforcer
        from transformers import set_seed

        opts = PROFILES[profile]
        prior_error = None
        prior_reply = None
        prompt = judging.indexed.prompt([task]) + judging.EXTENSION + judge_recovery.INVARIANTS
        prompt += "\nReturn the single complete JSON object only. JSON Schema:\n"
        schema = judge_recovery.wire_schema("groq", task)
        props = schema["properties"]["evaluations"]["items"]["properties"]
        for name in ("fact_scores", "answer_span_ids"):
            props[name].update(minItems=len(task["key_facts"]), maxItems=len(task["key_facts"]))
        count = len(task["citations"]) if task["student_evidence_available"] else 0
        props["citation_assessments"].update(minItems=count, maxItems=count)
        schema["properties"]["evaluations"].update(minItems=1, maxItems=1)
        prompt += json.dumps(schema, ensure_ascii=False)
        for attempt in range(3):
            final_prompt = prompt
            messages = [{"role": "user", "content": final_prompt}]
            if prior_error:
                if prior_reply and len(prior_reply) <= 5000:
                    messages.append({"role": "assistant", "content": prior_reply})
                messages.append({"role": "user", "content": "The previous reply failed validation: " + prior_error +
                                  ". Repair the format or grounding issue under the same rubric without assuming a grade."})
            inputs = self.tokenizer.apply_chat_template(messages,
                                                        add_generation_prompt=True, tokenize=True,
                                                        return_dict=True, return_tensors="pt").to("cuda:0")
            n = inputs["input_ids"].shape[-1]
            generation = copy.deepcopy(self.model.generation_config)
            generation.do_sample = opts["do_sample"]
            generation.max_new_tokens = opts["max_new_tokens"]
            generation.temperature = 1.0
            generation.top_p = 1.0
            generation.top_k = 50
            generation.eos_token_id = self.tokenizer.eos_token_id
            parser = JsonSchemaParser(schema, config=CharacterLevelParserConfig(max_consecutive_whitespaces=3))
            enforcer = TokenEnforcer(self.decoder, parser)

            def prefix(_batch_index, ids):
                return enforcer.get_allowed_tokens(ids.tolist()).allowed_tokens
            score.require(n + generation.max_new_tokens <= self.model.config.max_position_embeddings,
                          "judge context budget without truncation")
            set_seed(SEED + attempt)
            with torch.inference_mode():
                ids = self.model.generate(**inputs, generation_config=generation, prefix_allowed_tokens_fn=prefix)[0, n:]
            raw = self.tokenizer.decode(ids, skip_special_tokens=True)
            try:
                payload = {"choices": [{"finish_reason": "stop" if len(ids) < generation.max_new_tokens else "length",
                                         "message": {"content": raw.strip()}}]}
                return judge_recovery.validate(payload, task, Validator)
            except Exception as error:
                if hasattr(error, "absolute_path") and hasattr(error, "validator"):
                    field = ".".join(str(item) for item in error.absolute_path)
                    prior_error = f"JSON schema {error.validator} failed at {field or 'root'}"
                elif isinstance(error, json.JSONDecodeError):
                    prior_error = "Malformed or incomplete JSON object"
                else:
                    prior_error = str(error)[:170] or type(error).__name__
                prior_reply = raw.strip()
        raise ValueError(prior_error)


def calibrate():
    judge = Judge()
    outcomes = {}
    chosen = None
    for profile in PROFILES:
        rows = []
        for task, expected in fixtures():
            try:
                vote = judge.complete(task, profile)
                passed = vote["correctness"] == expected
                if task["deterministic_abstention"]:
                    category = "incorrect_abstention" if task["gold_answerable"] else "correct_abstention"
                    passed &= vote["evidence_support"] is None and vote["abstention_category"] == category
                else:
                    passed &= vote["abstention_category"] not in ("correct_abstention", "incorrect_abstention")
                result = {"expected": expected, "actual": vote["correctness"], "passed": bool(passed)}
            except Exception as error:
                result = {"expected": expected, "error": str(error)[:170] or type(error).__name__, "passed": False}
            rows.append(result)
            print(json.dumps({"event": "fictional_case", "profile": profile,
                              "checked": len(rows), "passed": result["passed"]}), flush=True)
        outcomes[profile] = {"passed": sum(r["passed"] for r in rows), "total": len(rows), "cases": rows}
        print(json.dumps({"event": "private_fictional_calibration", "profile": profile,
                          "passed": outcomes[profile]["passed"], "total": len(rows)}), flush=True)
        if len(rows) == 9 and all(r["passed"] for r in rows):
            chosen = profile
            break
    result = {"status": "calibrated" if chosen else "calibration_failed", "model": MODEL, "revision": REVISION,
              "selected_profile": chosen, "profiles": outcomes, "load_seconds": judge.load_seconds}
    core.write_json(CALIBRATION, result)


def prepare_tasks():
    calibration = score.read(CALIBRATION)
    score.require(calibration["status"] == "calibrated", "fictional calibration")
    _, root, _, _, response = score.inputs()
    packets = list(score.task_index(root, response).values())
    random.Random(SEED).shuffle(packets)
    score.require(len(packets) == 456, "expected private packet inventory")
    for worker in (0, 1):
        core.write_rows(STATE / f"packets_{worker}.jsonl", packets[worker::2])


def worker(index):
    calibration = score.read(CALIBRATION)
    profile = calibration["selected_profile"]
    score.require(calibration["status"] == "calibrated", "private judge profile calibration")
    judge = Judge()
    packets = core.rows(STATE / f"packets_{index}.jsonl")
    path = STATE / f"votes_{index}.jsonl"
    failed = 0
    processed = 0
    deadline = time.monotonic() + SCORING_SECONDS
    with path.open("w") as output:
        for number, task in enumerate(packets, 1):
            if time.monotonic() >= deadline:
                break
            processed = number
            try:
                vote = judge.complete(task, profile)
                output.write(json.dumps({"evaluation_id": task["evaluation_id"], "vote": vote}) + "\n")
                output.flush()
            except Exception:
                failed += 1
            if number % 25 == 0 or number == len(packets):
                print(json.dumps({"event": "private_judging_progress", "worker": index,
                                  "processed": number, "valid": number - failed, "total": len(packets)}), flush=True)
    core.write_json(STATE / f"progress_{index}.json", {"processed": processed, "failed": failed, "requested": len(packets)})


def finish():
    calibration = score.read(CALIBRATION)
    receipt, root, gold, contexts, response = score.inputs()
    # Rebuild the identical private-to-opaque mapping used by both workers.
    tasks = score.task_index(root, response)
    rows = [row for worker in (0, 1) for row in core.rows(STATE / f"votes_{worker}.jsonl")]
    votes = {row["evaluation_id"]: row["vote"] for row in rows}
    score.require(len(votes) == len(rows), "unique judge votes")
    metrics = score.summarise(receipt, gold, contexts, response, tasks, votes)
    profile = calibration["selected_profile"]
    metrics["semantic_scoring"].update(judge_model=MODEL, judge_revision=REVISION,
                                       rubric="motor-semantic-v2.2 with D1000 citation-extension and strict validator",
                                       profile=profile, generation=PROFILES[profile], seed=SEED,
                                       historical_comparison="Original greedy reference table used Gemini and Groq.",
                                       calibration=calibration,
                                       workers=[score.read(STATE / f"progress_{i}.json") for i in (0, 1)])
    core.write_json(STATUS, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibrate", "prepare", "worker", "finish"))
    parser.add_argument("worker", type=int, nargs="?")
    args = parser.parse_args()
    try:
        if args.phase == "calibrate":
            calibrate()
        elif args.phase == "prepare":
            prepare_tasks()
        elif args.phase == "worker":
            worker(args.worker)
        else:
            finish()
    except Exception as error:
        import traceback
        frames = traceback.extract_tb(error.__traceback__)
        print(json.dumps({"phase": args.phase, "error": type(error).__name__,
                          "locations": [f"{Path(f.filename).name}:{f.lineno}" for f in frames]}), flush=True)
        raise SystemExit(1) from None
