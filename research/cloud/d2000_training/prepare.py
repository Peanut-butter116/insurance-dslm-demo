"""Create a private D2000 export by exactly replaying the D1000 eligibility procedure."""
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tarfile

from experiments import core
from experiments.prepare_milestone_sft import PROMPT_VERSION, grouped_split, messages

RUN_ID = "d2000-v4-ministral3b-d1000-recipe-t05"
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = WORK / RUN_ID
D1000_ARCHIVE = "976b98ac2b1ccc0d1bae15d570d30ca733e831b8e1cf447043cbe80a98149a12"
D1000_BUNDLE = "d412f592d023c5be246c741cf0d04361eb8096f2ec5d8f0ce265603eb72acb32"
D1000_ADAPTER = "7347f3709600d50dc94efd543fa73710a0d901397da2e283c037667df09453cb"
SOURCE_PINS = {
    "d1000": ("b7b0c3a1c4d1a8ffb11f3efe720470e68d2001a801f118047405dcc3b73ac047",
              "b295d36c12dd2cb2087e2535e3b63d468197ed68f07f0edc8023beb4624b732f", 1000),
    "d1988": ("becec1a105a82f4d26af8fb566dd0452bd394c288a30757c38774a7ad47069c3",
              "46064f549c6aae672a3c29d8c9a70833f02c0cf2cf4484e701339d10292f6ffe", 1988),
}
MODELS = ("qwen3b", "ministral3b", "smollm1b7")
EVALUATION = {
    "gold.jsonl": "f693ba2fe902fa2ae939c0d410c917713918d54c208a06c3341613f4b6b67a98",
    "tasks.jsonl": "beae4713f14f859e16bfd2e5aa9f66bae6396b6a570212362a80be7819f3ea64",
    "contexts.jsonl": "0a4cd5de543b10ea7d97aef6603ea5865580987122c166f188850c8303b13c24",
    "chunks.jsonl": "2045945f6dca2e985eb74180adf630e940c639ca62967f3b70ee042835fa01b6",
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(value, description):
    if not value:
        raise ValueError(description)


def load_source(name):
    manifest_pin, jsonl_pin, count = SOURCE_PINS[name]
    stem = f"uk_motor_qa_{name}"
    [manifest_path] = [path for path in INPUT.rglob(stem + "_manifest.json") if sha(path) == manifest_pin]
    manifest = json.loads(manifest_path.read_text())
    source_path = manifest_path.with_name(stem + ".jsonl")
    require(sha(source_path) == jsonl_pin == manifest["files"][source_path.name], "source JSONL pin")
    records = sorted(core.rows(source_path), key=lambda row: row["example_id"])
    ids = [record["example_id"] for record in records]
    require(len(ids) == len(set(ids)) == count and ids == sorted(manifest["record_ids"]), "source IDs")
    return records


def read_anchor():
    [archive] = [path for path in INPUT.rglob("artifacts.bin")
                 if (path.parent/"progress.json").is_file()
                 and json.loads((path.parent/"progress.json").read_text()).get("artifacts_sha256") == D1000_ARCHIVE]
    require(sha(archive) == D1000_ARCHIVE, "D1000 archive hash")
    worker = "runs/ministral3b"
    names = {"config.json", "bundle/manifest.json", "bundle/bundle_hashes.json",
             f"{worker}/configuration.json", f"{worker}/full/receipt.json", f"{worker}/full/training.json"}
    names |= {f"bundle/{key}-{split}.jsonl" for key in MODELS for split in ("train","validation")}
    names |= {f"evaluation/{name}" for name in (*EVALUATION, "manifest.json")}
    out = {}
    with tarfile.open(archive, "r|gz") as stream:
        for entry in stream:
            if entry.isfile() and entry.name in names:
                out[entry.name] = stream.extractfile(entry).read()
                if out.keys() == names:
                    break
    require(out.keys() == names, "D1000 archive members")
    require(hashlib.sha256(out["bundle/manifest.json"]).hexdigest() == D1000_BUNDLE, "D1000 manifest")
    receipt = json.loads(out[f"{worker}/full/receipt.json"])
    require(receipt["passed"] and receipt["adapter_sha256"] == D1000_ADAPTER
            and receipt["dataset_manifest_sha256"] == D1000_BUNDLE, "D1000 completed run binding")
    for name, expected in EVALUATION.items():
        require(hashlib.sha256(out[f"evaluation/{name}"]).hexdigest() == expected, "frozen evaluation file pin")
    for name, expected in json.loads(out["bundle/bundle_hashes.json"]).items():
        if f"bundle/{name}" in out:
            require(hashlib.sha256(out[f"bundle/{name}"]).hexdigest() == expected, "D1000 encoded file pin")
    return out


def encode_population(records, config):
    from transformers import AutoTokenizer
    encodings = {}
    failure = {}
    for key, spec in config["models"].items():
        kw = {"fix_mistral_regex": True} if spec["class"] == "mistral3" else {}
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"], **kw)
        encoded = {}
        try:
            for row in records:
                chat = messages(row)
                cap = config["training"]["max_length"]
                if len(core.token_ids(tokenizer, chat)) <= cap:
                    encoded[row["example_id"]] = core.encode_training(tokenizer, chat, cap)
        except ValueError as exc:
            if key != "deepseek1b5" or str(exc) != "Chat template does not preserve the prompt prefix; refuse unsafe masking":
                raise
            failure[key] = {"type": type(exc).__name__, "reason": str(exc)}
        else:
            encodings[key] = encoded
    require(set(encodings) == set(MODELS) and set(failure) == {"deepseek1b5"}, "D1000 tokenizer cohort")
    return encodings, failure


def split_population(records, encodings, gold, config):
    protected = {(citation["doc_file"], str(citation["page"]))
                 for row in gold if row["split"] in ("test", "dev") for citation in row["gold_citations"]}
    protected_ids = {row["example_id"] for row in records if any(
        (item["policy_id"], str(item["page"])) in protected for item in row["evidence_text"])}
    common = set.intersection(*(set(encoded) for encoded in encodings.values())) - protected_ids
    train, validation = grouped_split([row for row in records if row["example_id"] in common],
                                      config["seed"], config["validation_fraction"])
    exclusions = [{"record_id": row["example_id"],
                   "reason": ("protected_supporting_page_overlap" if row["example_id"] in protected_ids
                              else "whole_record_over_2048_or_mask_incompatible")}
                  for row in records if row["example_id"] not in common]
    require(len(train) + len(validation) + len(exclusions) == len(records), "training population arithmetic")
    by_id = {row["example_id"]: row for row in records}
    train_questions = {core.common.norm(by_id[eid]["question"]) for eid in train}
    validation_questions = {core.common.norm(by_id[eid]["question"]) for eid in validation}
    test_questions = {core.common.norm(row["question"]) for row in gold}
    require(not (set(train) & set(validation)) and not (train_questions & validation_questions), "train/validation overlap")
    require(not ((train_questions | validation_questions) & test_questions), "exact frozen test question overlap")
    require(not (set(train + validation) & protected_ids), "frozen protected page overlap")
    return train, validation, exclusions


def run():
    require(WORK.is_dir() and INPUT.is_dir(), "hosted private runtime required")
    require(importlib.metadata.version("transformers") == "5.19.0", "historical tokenizer library")
    historical = read_anchor()
    config = json.loads(historical["config.json"])
    observed = json.loads(historical["runs/ministral3b/configuration.json"])
    training = json.loads(historical["runs/ministral3b/full/training.json"])
    require(observed["config"] == config and observed["gpu"] == "Tesla T4"
            and training["epoch"] == config["training"]["epochs"], "completed D1000 training recipe")
    require(config["models"]["ministral3b"]["revision"] == "8491af399e7ad92759da849790a5f7e6c2fdfbc4",
            "completed Ministral revision")
    old, new = load_source("d1000"), load_source("d1988")
    expanded = {row["example_id"]: row for row in new}
    require(all(expanded.get(row["example_id"]) == row for row in old), "D1000 source lineage in v4")
    gold = [json.loads(line) for line in historical["evaluation/gold.jsonl"].splitlines() if line]
    require(len(gold) == 76, "frozen motor test denominator")
    encodings, failures = encode_population(new, config)
    old_train, old_val, old_excluded = split_population(old, encodings, gold, config)
    old_manifest = json.loads(historical["bundle/manifest.json"])
    require((old_train, old_val) == (old_manifest["train_ids"], old_manifest["validation_ids"]), "D1000 split replay")
    require({r["record_id"]: r["reason"] for r in old_excluded} ==
            {r["record_id"]: r["reason"] for r in old_manifest["excluded"]}, "D1000 exclusions replay")
    for key in MODELS:
        for split in ("train", "validation"):
            for line in historical[f"bundle/{key}-{split}.jsonl"].splitlines():
                row = json.loads(line)
                require(encodings[key][row.pop("source_record_id")] == row, "D1000 input and label replay")
    train, validation, excluded = split_population(new, encodings, gold, config)
    evaluation = dict(config["evaluation"], do_sample=True, temperature=0.5)
    result = {
        "run_id": RUN_ID, "status": "export_ready", "source_version": 4, "source_rows": len(new),
        "source_verification_counts": {"verified": 462, "unverified": 1526},
        "exclude_reason_counts": dict(Counter(row["reason"] for row in excluded)),
        "excluded_rows": len(excluded), "training_rows": len(train), "validation_rows": len(validation),
        "d1000_replay": {"source": len(old), "train": len(old_train), "validation": len(old_val),
                         "excluded": dict(Counter(row["reason"] for row in old_excluded)),
                         "exact_original_encodings": True, "completed_steps": training["steps"],
                         "training_loss": training["loss"], "validation_loss": training["validation"]["eval_loss"],
                         "versions": observed["versions"], "gpu": observed["gpu"], "config": config},
        "historical_train_retained": len(set(old_train) & set(train)),
        "historical_validation_retained": len(set(old_val) & set(validation)),
        "frozen_evaluation": {"questions": 76, "file_sha256": EVALUATION,
                              "exact_question_and_supporting_page_overlap": 0},
        "evaluation_generation": evaluation, "training_started": False,
    }
    (ROOT/"bundle").mkdir(parents=True, exist_ok=False)
    (ROOT/"evaluation").mkdir()
    for name, blob in historical.items():
        if name.startswith("evaluation/"):
            (ROOT/name).write_bytes(blob)
    manifest = {
        "run_id": RUN_ID, "source_manifest_sha256": SOURCE_PINS["d1988"][0],
        "source_jsonl_sha256": SOURCE_PINS["d1988"][1], "source_rows": len(new),
        "eligible_rows": len(train)+len(validation), "models": config["models"],
        "prompt_version": PROMPT_VERSION, "validation_policy": "Original question-grouped 10% split",
        "seed": config["seed"], "excluded": excluded, "train_ids": train, "validation_ids": validation,
        "model_preflight_failures": failures, "selection_permitted": False,
    }
    for split, ids in (("train", train), ("validation", validation)):
        core.write_rows(ROOT/"bundle"/f"ministral3b-{split}.jsonl",
                        [{"source_record_id": eid, **encodings["ministral3b"][eid]} for eid in ids])
    core.write_json(ROOT/"bundle/manifest.json", manifest)
    core.write_json(ROOT/"bundle/bundle_hashes.json", {p.name: sha(p) for p in (ROOT/"bundle").glob("*.jsonl")})
    core.write_json(ROOT/"config.json", dict(config, evaluation=evaluation))
    result["bundle_manifest_sha256"] = sha(ROOT/"bundle/manifest.json")
    result["training_jsonl_sha256"] = sha(ROOT/"bundle/ministral3b-train.jsonl")
    core.write_json(WORK/"d2000_export_receipt.json", result)


if __name__ == "__main__":
    run()
