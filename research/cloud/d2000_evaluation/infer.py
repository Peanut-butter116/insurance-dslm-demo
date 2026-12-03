"""Replay the frozen motor benchmark with one matched sampled generation protocol."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tarfile
import time

from experiments import core
from experiments.six_model_benchmark import normalise_answer
from cloud.d2000_training.prepare import D1000_ARCHIVE, D1000_ADAPTER, EVALUATION, INPUT, WORK, require, sha

KEY = "ministral3b"
RUN = "d2000-v4-ministral3b-d1000-recipe-t05"
D2000_ADAPTER = "9bd549795c159580e505551aa8993f432ba881e405a218043557bb31457d9806"
GROUPS = ("base", "d1000", "d2000")
ROOT = WORK / "matched_eval"
SEED = 0


def read(path):
    return json.loads(path.read_text())


def prepare():
    [archive] = [p for p in INPUT.rglob("artifacts.bin")
                 if (p.parent / "progress.json").is_file()
                 and read(p.parent / "progress.json").get("artifacts_sha256") == D1000_ARCHIVE]
    require(sha(archive) == D1000_ARCHIVE, "D1000 archive pin")
    [new_receipt] = [p for p in INPUT.rglob("d2000_train_receipt.json")
                    if read(p).get("adapter_sha256") == D2000_ADAPTER]
    completed = read(new_receipt)
    require(completed["run_id"] == RUN and completed["status"] == "ready_for_evaluation"
            and completed["reload_passed"] and completed["completed_steps"] == 410, "D2000 completion")
    mounted = new_receipt.parent / RUN
    new_adapter = new_receipt.parent / completed["adapter_path"]
    require(sha(new_adapter / "adapter_model.safetensors") == D2000_ADAPTER, "D2000 adapter pin")
    import shutil
    ROOT.mkdir()
    shutil.copytree(new_adapter, ROOT / "adapters" / "d2000")
    old_files = {"config.json", "runs/ministral3b/full/receipt.json",
                 *(f"evaluation/{name}" for name in (*EVALUATION, "manifest.json")),
                 *(f"runs/ministral3b/full/adapter/{name}"
                   for name in ("adapter_config.json", "adapter_model.safetensors"))}
    result = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name in old_files:
                raw = tar.extractfile(member).read()
                if member.name.startswith("runs/ministral3b/full/adapter/"):
                    path = ROOT / "adapters" / "d1000" / Path(member.name).name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                else:
                    result[member.name] = raw
    require(old_files - result.keys() == {"runs/ministral3b/full/adapter/adapter_config.json",
                                         "runs/ministral3b/full/adapter/adapter_model.safetensors"},
            "historical evaluation files")
    historic = json.loads(result["runs/ministral3b/full/receipt.json"])
    require(historic["passed"] and historic["adapter_sha256"] == D1000_ADAPTER
            and sha(ROOT / "adapters/d1000/adapter_model.safetensors") == D1000_ADAPTER, "D1000 trained adapter")
    cfg = json.loads(result["config.json"])
    require(not cfg["evaluation"]["do_sample"] and cfg["seed"] == 0, "historic decoding settings")
    new_cfg = read(mounted / "config.json")
    require(new_cfg["models"][KEY] == cfg["models"][KEY] and new_cfg["evaluation"] ==
            dict(cfg["evaluation"], do_sample=True, temperature=0.5), "matched config")
    for name, expected in EVALUATION.items():
        payload = result[f"evaluation/{name}"]
        require(hashlib.sha256(payload).hexdigest() == sha(mounted / "evaluation" / name) == expected,
                "frozen benchmark identity")
    for name in (*EVALUATION, "manifest.json"):
        path = ROOT / "evaluation" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(result[f"evaluation/{name}"])
    gold = {row["id"]: row for row in core.rows(ROOT / "evaluation/gold.jsonl")}
    tasks = core.rows(ROOT / "evaluation/tasks.jsonl")
    expected = {(qid, mode) for qid in gold for mode in ("closedbook", "openbook")}
    require(len(gold) == 76 and len(tasks) == 152 and {(t["qid"], t["mode"]) for t in tasks} == expected,
            "frozen task population")
    require(sum(row["answerable"] for row in gold.values()) == 67, "reference answerability")
    core.write_json(ROOT / "config.json", new_cfg)
    core.write_json(ROOT / "expected_runtime.json", historic["versions"])


def infer(group):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import set_seed

    cfg = read(ROOT / "config.json")
    core.config = lambda: cfg
    expected = read(ROOT / "expected_runtime.json")
    versions = {p: importlib.metadata.version(p) for p in expected}
    require(versions == expected, "pinned inference libraries")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "Tesla T4",
            "historical inference GPU")
    model, tokenizer = core.load_model(KEY)
    generation = copy.deepcopy(model.generation_config)
    generation.do_sample = True
    generation.temperature = 0.5
    generation.max_new_tokens = cfg["evaluation"]["max_new_tokens"]
    generation.pad_token_id = tokenizer.pad_token_id
    if group != "base":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = PeftModel.from_pretrained(model, ROOT / "adapters" / group, is_trainable=False)
    model.eval()
    effective, unused = model._prepare_generation_config(copy.deepcopy(generation))
    require(not unused, "generation configuration call")
    settings = effective.to_dict()
    for field in ("_from_model_config", "transformers_version"):
        settings.pop(field, None)
    require(settings["temperature"] == 0.5 and settings["do_sample"] is True
            and settings["max_new_tokens"] == 700, "effective sampled settings")
    output = ROOT / "predictions" / group
    output.mkdir(parents=True, exist_ok=False)
    path = output / "responses.jsonl"
    with path.open("w") as handle:
        for number, task in enumerate(core.rows(ROOT / "evaluation/tasks.jsonl"), 1):
            identity = task["qid"] + "/" + task["mode"]
            ids = core.token_ids(tokenizer, task["messages"], True)
            require(len(ids) + generation.max_new_tokens <= cfg["evaluation"]["max_total_tokens"],
                    "frozen no-truncation budget")
            inputs = torch.tensor([ids], device=model.device)
            # Reset to the same seed for each task so unrelated output lengths do
            # not move subsequent questions to a different random stream.
            set_seed(SEED)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=copy.deepcopy(generation))
            raw = tokenizer.decode(result[0, len(ids):], skip_special_tokens=True)
            row = {
                "task_id": identity, "qid": task["qid"],
                "condition": ("base" if group == "base" else "sft") + ("-rag" if task["mode"] == "openbook" else ""),
                "model": cfg["models"][KEY], "raw_answer": raw, **normalise_answer(raw, False),
                "seconds": time.monotonic() - started, "prompt_tokens": len(ids),
                "output_tokens": len(result[0]) - len(ids),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if number % 25 == 0:
                print(json.dumps({"group": group, "completed": number, "requested": 152}), flush=True)
    core.write_json(output / "receipt.json", {"group": group, "completed": number, "generation_config": settings,
                                              "seed": SEED, "seed_scope": "reset before every generation call",
                                              "prediction_sha256": sha(path), "runtime": versions})


def finish():
    receipts = {group: read(ROOT / "predictions" / group / "receipt.json") for group in GROUPS}
    settings = receipts["base"]["generation_config"]
    require(all(r["generation_config"] == settings and r["seed"] == SEED and r["completed"] == 152
                for r in receipts.values()), "matched effective decoding settings")
    tasks = {row["qid"] + "/" + row["mode"] for row in core.rows(ROOT / "evaluation/tasks.jsonl")}
    for group in GROUPS:
        rows = core.rows(ROOT / "predictions" / group / "responses.jsonl")
        require(len(rows) == 152 and {r["task_id"] for r in rows} == tasks, "unique generation coverage")
    core.write_json(WORK / "d2000_matched_inference_receipt.json", {
        "status": "inference_complete", "questions": 76, "conditions": 6, "predictions": 456,
        "reused_predictions": 0, "base_prediction_reuse_across_datasets": True,
        "historical_decoding": {"do_sample": False, "max_new_tokens": 700},
        "generation_config": settings, "seed": SEED, "seed_scope": receipts["base"]["seed_scope"],
        "frozen_hashes": EVALUATION, "adapter_sha256": {"d1000": D1000_ADAPTER, "d2000": D2000_ADAPTER},
        "group_receipts": receipts,
    })
    import shutil
    shutil.rmtree(ROOT / "adapters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "finish", *GROUPS))
    phase = parser.parse_args().phase
    if phase == "prepare":
        prepare()
    elif phase == "finish":
        finish()
    else:
        infer(phase)
