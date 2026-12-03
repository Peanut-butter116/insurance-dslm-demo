"""One fictional scenario-classifier check for the approved offline Kaggle job."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import sys
from time import perf_counter

from audit import HERE, INTENTS, SCENARIOS, validate, write_json

QUESTION = "My car was stolen yesterday. Will the policy provide a courtesy car?"
EXPECTED_SCENARIO = "courtesy_replacement_vehicle"
DEFAULT_MODEL = Path("/kaggle/input/qwen2.5/transformers/1.5b-instruct/1")
MODEL_INPUT = "qwen-lm/qwen2.5/transformers/1.5b-instruct/1"
WEIGHT_BYTES = 3_087_467_144
MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def inspect_packages():
    pins = dict(re.findall(r"^([a-z0-9-]+)==([^\s]+)",
                           (HERE / "classifier-cpu-cp313.lock").read_text(), re.MULTILINE))
    installed = {}
    for name in pins:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    libc, libc_version = platform.libc_ver()
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "machine": platform.machine(), "libc": libc,
            "libc_version": libc_version, "available_cpu_cores": len(os.sched_getaffinity(0)),
            "expected_packages": pins, "installed_packages": installed,
            "versions_match": pins == installed}


def compatible_host(inventory):
    version = re.match(r"^(\d+)\.(\d+)", inventory["libc_version"])
    return (inventory["implementation"] == "CPython" and sys.version_info[:2] == (3, 13)
            and inventory["system"] == "Linux" and inventory["machine"] == "x86_64"
            and inventory["libc"] == "glibc" and version is not None
            and tuple(map(int, version.groups())) >= (2, 28))


def check_response(text):
    receipt = {"json_parsed": False, "labels_valid": False, "expected_primary": False,
               "primary_in_codebook": False, "intent_in_codebook": False,
               "labels": None, "status": "fail"}
    try:
        label = json.loads(text)
    except json.JSONDecodeError:
        return receipt
    receipt["json_parsed"] = True
    if not isinstance(label, dict):
        return receipt
    actual = {key: label.get(key) for key in ("primary_scenario", "question_intent")}
    receipt["labels"] = {key: value if isinstance(value, str) and len(value) <= 80 else None
                         for key, value in actual.items()}
    receipt["primary_in_codebook"] = receipt["labels"]["primary_scenario"] in SCENARIOS
    receipt["intent_in_codebook"] = receipt["labels"]["question_intent"] in INTENTS
    receipt["expected_primary"] = receipt["labels"]["primary_scenario"] == EXPECTED_SCENARIO
    try:
        validate("scenario", {"question": QUESTION}, label)
    except (KeyError, ValueError, TypeError, IndexError):
        return receipt
    receipt["labels_valid"] = True
    receipt["labels"] = label
    receipt["status"] = "pass" if receipt["expected_primary"] else "fail"
    return receipt


def generate(model_dir, metrics, receipt_path):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      CUDA_VISIBLE_DEVICES="")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                 trust_remote_code=False, use_safetensors=True,
                                                 dtype=torch.float32).eval()
    metrics["model_load_seconds"] = round(perf_counter() - start, 3)
    prompt = (HERE / "PROMPTS.md").read_text().split("# scenario\n", 1)[1].split("\n# evidence\n", 1)[0]
    messages = [{"role": "system", "content": (HERE / "CODEBOOK.md").read_text() + "\n" + prompt},
                {"role": "user", "content": json.dumps({"question": QUESTION})}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    config = GenerationConfig(do_sample=False, max_new_tokens=96, num_beams=1,
                              eos_token_id=model.generation_config.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)
    metrics.update(generation_calls=1, status="generation_started")
    write_json(receipt_path, metrics)
    start = perf_counter()
    with torch.inference_mode():
        result = model.generate(**inputs, generation_config=config)
    metrics["inference_seconds"] = round(perf_counter() - start, 3)
    return tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/offline_classifier_smoke.json"))
    args = parser.parse_args()
    inventory = inspect_packages()
    receipt = {"scope": "fictional_question_smoke", "project_questions_opened": 0,
               "model": MODEL_INPUT, "attempts": 0, "generation_calls": 0,
               "environment": inventory, "compatible_host": compatible_host(inventory),
               "model_load_seconds": None, "inference_seconds": None, "peak_rss_mib": None,
               "status": "preflight_only"}
    if not args.inventory_only:
        alternate = Path("/kaggle/input/models") / MODEL_INPUT
        model_dir = args.model_dir or (alternate if alternate.is_dir() else DEFAULT_MODEL)
        missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
        weights_match = not missing and (model_dir / "model.safetensors").stat().st_size == WEIGHT_BYTES
        receipt.update(missing_model_files=missing, weights_size_matches=weights_match)
        if not receipt["compatible_host"]:
            receipt["status"] = "blocked_incompatible_host"
        elif not weights_match:
            receipt["status"] = "blocked_model_attachment"
        elif not inventory["versions_match"]:
            receipt["status"] = "blocked_package_preflight"
        else:
            receipt.update(attempts=1, status="loading_model")
            write_json(args.output, receipt)
            try:
                receipt.update(check_response(generate(model_dir, receipt, args.output)))
            except Exception as exc:
                receipt.update(status="runtime_failure", error_type=type(exc).__name__)
            receipt["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
