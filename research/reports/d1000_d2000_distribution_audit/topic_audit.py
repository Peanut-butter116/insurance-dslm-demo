"""Full source-only topic audit. Persists counts and runtime metadata only."""
from collections import Counter
import json
import os
from pathlib import Path
import re
from time import monotonic
from traceback import extract_tb

from audit import SOURCE_PINS, digest, load_source, sha, write_json
from offline_classifier_smoke import (DEFAULT_MODEL, MODEL_FILES, MODEL_INPUT, WEIGHT_BYTES,
                                     compatible_host, inspect_packages)

HERE = Path(__file__).resolve().parent
OUTPUT = Path("/kaggle/working/topic_audit_receipt.json")
PROMPT_VERSION = "motor-topic-v1"
GROUPS = ("D1000", "D2000_only")
CHUNK_SIZE = 128
BATCH_SIZE = 24
CAP = 16
RETRY_CAP = 32


def manifest(name, run):
    [path] = [path for path in Path("/kaggle/input").rglob(name)
              if sha(path) == SOURCE_PINS[run][0]]
    return path


def source_questions():
    left = load_source("D1000", manifest("uk_motor_qa_d1000_manifest.json", "D1000"))
    right = load_source("D2000", manifest("uk_motor_qa_d1988_manifest.json", "D2000"))
    if len(right.keys() - left.keys()) != 988 or not all(
        record == right.get(eid) for eid, record in left.items()
    ):
        raise ValueError("Source cohort identity differs from the verified union.")
    if {right[eid]["insurer"] for eid in right.keys() - left.keys()} != {"Hastings Direct"}:
        raise ValueError("Addition insurer differs from the verified aggregate receipt.")
    return [("D1000" if eid in left else "D2000_only", right[eid]["question"])
            for eid in sorted(right, key=lambda key: digest([PROMPT_VERSION, key]))]


def topics(prompt):
    return tuple(re.findall(r"^(?:\d\d )?([a-z_]+) — ", prompt, re.MULTILINE))


def common_prefix(sequences):
    low, high = min(sequences), max(sequences)
    size = next((i for i, (a, b) in enumerate(zip(low, high)) if a != b), len(low))
    return low[:size]


class LocalJudge:
    def __init__(self, prompt, questions, allowed):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.cache_utils import DynamicCache

        self.torch, self.cache_class = torch, DynamicCache
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        resolved = Path("/kaggle/input/models") / MODEL_INPUT
        path = resolved if resolved.is_dir() else DEFAULT_MODEL
        if not all((path / name).is_file() for name in MODEL_FILES) or (
            path / "model.safetensors").stat().st_size != WEIGHT_BYTES:
            raise ValueError("Pinned local model mount is incomplete.")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                         trust_remote_code=False, use_safetensors=True,
                                                         dtype=torch.float32).eval()
        self.eos = self.model.generation_config.eos_token_id
        self.eos = {self.eos} if isinstance(self.eos, int) else set(self.eos)
        self.allowed = set(allowed)
        self.label_prefixes = {label[:i] for label in allowed for i in range(len(label) + 1)}
        self.pad = self.tokenizer.pad_token_id
        inputs = self.tokenizer.apply_chat_template([
            [{"role": "system", "content": prompt}, {"role": "user", "content": question}]
            for _, question in questions
        ], add_generation_prompt=True, tokenize=True, return_dict=False)
        prefix = common_prefix(inputs)
        self.prefix_len = len(prefix)
        if not prefix or any(len(x) <= len(prefix) for x in inputs):
            raise ValueError("Cannot safely split the shared prefix.")
        self.tails = [seq[len(prefix):] for seq in inputs]
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([prefix]), use_cache=True, logits_to_keep=1)
            self.prefix_cache = out.past_key_values.to_legacy_cache()

    def labels(self, indexes, cap):
        torch = self.torch
        tails = [self.tails[i] for i in indexes]
        width = max(map(len, tails))
        tail_pad = [width - len(seq) for seq in tails]
        ids = torch.tensor([[self.pad] * pad + seq for pad, seq in zip(tail_pad, tails)])
        attention = torch.tensor([[1] * self.prefix_len + [0] * pad + [1] * len(seq)
                                  for pad, seq in zip(tail_pad, tails)])
        with torch.inference_mode():
            cache = self.cache_class.from_legacy_cache(tuple(
                (k.repeat(len(tails), 1, 1, 1), v.repeat(len(tails), 1, 1, 1))
                for k, v in self.prefix_cache))
            outputs = [[] for _ in tails]
            active = [True for _ in tails]
            for _ in range(cap):
                position = (attention.cumsum(dim=-1) - 1).clamp_min(0)[:, -ids.shape[1]:]
                reply = self.model(input_ids=ids, attention_mask=attention, position_ids=position,
                                   past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = reply.past_key_values
                next_ids = reply.logits[:, -1, :].argmax(dim=-1).tolist()
                for i, token in enumerate(next_ids):
                    if active[i] and token in self.eos:
                        active[i] = False
                    elif active[i]:
                        outputs[i].append(token)
                        text = self.tokenizer.decode(outputs[i], skip_special_tokens=False).strip()
                        if text in self.allowed or text not in self.label_prefixes:
                            active[i] = False
                if not any(active):
                    break
                ids = torch.tensor([[token if live else self.pad] for token, live in zip(next_ids, active)])
                attention = torch.cat((attention, torch.ones((len(tails), 1), dtype=attention.dtype)), dim=-1)
        replies = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        return [label if label in self.allowed else None for label in map(str.strip, replies)]


def classify_chunk(judge, questions, indexes, allowed):
    counts = {group: dict.fromkeys(allowed, 0) for group in GROUPS}
    tries = Counter()
    retries = []
    ordered = sorted(indexes, key=lambda i: len(judge.tails[i]))
    for offset in range(0, len(ordered), BATCH_SIZE):
        batch = ordered[offset:offset + BATCH_SIZE]
        for index, label in zip(batch, judge.labels(batch, CAP), strict=True):
            if label is None:
                retries.append(index)
                tries[questions[index][0]] += 1
            else:
                counts[questions[index][0]][label] += 1
    for offset in range(0, len(retries), BATCH_SIZE):
        batch = retries[offset:offset + BATCH_SIZE]
        for index, label in zip(batch, judge.labels(batch, RETRY_CAP), strict=True):
            counts[questions[index][0]][label or "classification_failed"] += 1
    return {"counts": counts, "retried": {group: tries[group] for group in GROUPS}}


def verify_chunk(chunk, expected, allowed):
    if set(chunk["counts"]) != set(GROUPS) or set(chunk["retried"]) != set(GROUPS):
        raise ValueError("Aggregate chunk groups differ.")
    for group, counts in chunk["counts"].items():
        if set(counts) != set(allowed) or any(type(v) is not int or v < 0 for v in counts.values()):
            raise ValueError("Invalid chunk labels or counts.")
        if sum(counts.values()) != expected[group]:
            raise ValueError("Chunk counts differ from source partition.")
        if not counts["classification_failed"] <= chunk["retried"][group] <= expected[group]:
            raise ValueError("Invalid retry accounting.")


def main():
    inventory = inspect_packages()
    prompt = (HERE / "TOPIC_PROMPT.md").read_text()
    allowed = topics(prompt)
    if len(allowed) != 11 or len(set(allowed)) != 11:
        raise ValueError("Fixed codebook does not have 11 distinct labels.")
    start = monotonic()
    receipt = {"scope": "full_source_topics", "status": "starting", "model": MODEL_INPUT,
               "prompt_version": PROMPT_VERSION, "prompt_sha256": sha(HERE / "TOPIC_PROMPT.md"),
               "decoding": {"dtype": "float32", "method": "greedy", "batch_size": BATCH_SIZE,
                            "initial_max_new_tokens": CAP, "retry_max_new_tokens": RETRY_CAP,
                            "stop": "EOS, exact label, invalid label prefix or token cap",
                            "threads": 4}, "chunk_size": CHUNK_SIZE,
               "source_versions": {"D1000": 1, "D2000": 4},
               "expected": {"D1000": 1000, "D2000_only": 988}, "hastings_direct_additions": 988,
               "runtime": {key: inventory[key] for key in ("python", "machine", "available_cpu_cores")},
               "chunks": {}}
    write_json(OUTPUT, receipt)
    try:
        if not compatible_host(inventory) or not inventory["versions_match"]:
            raise RuntimeError("Offline package preflight failed.")
        questions = source_questions()
        if Counter(group for group, _ in questions) != receipt["expected"]:
            raise ValueError("Unexpected group counts.")
        all_labels = (*allowed, "classification_failed")
        partitions = [range(i, min(i + CHUNK_SIZE, len(questions)))
                      for i in range(0, len(questions), CHUNK_SIZE)]
        prior_path = HERE / "prior_topic_receipt.json"
        if prior_path.exists():
            prior = json.loads(prior_path.read_text())
            for key in ("model", "prompt_sha256", "chunk_size", "decoding", "source_versions", "expected"):
                if prior[key] != receipt[key]:
                    raise ValueError("Prior aggregate receipt has different pins.")
            for number, chunk in prior["chunks"].items():
                if number not in {str(i) for i in range(len(partitions))}:
                    raise ValueError("Unknown chunk ordinal.")
                verify_chunk(chunk, Counter(questions[i][0] for i in partitions[int(number)]), all_labels)
                receipt["chunks"][number] = chunk
        receipt["status"] = "running"
        write_json(OUTPUT, receipt)
        judge = LocalJudge(prompt, questions, allowed)
        for number, indexes in enumerate(partitions):
            if str(number) in receipt["chunks"]:
                continue
            if monotonic() - start > 7200 and receipt["chunks"]:
                receipt["status"] = "partial"
                break
            chunk = classify_chunk(judge, questions, indexes, all_labels)
            verify_chunk(chunk, Counter(questions[i][0] for i in indexes), all_labels)
            receipt["chunks"][str(number)] = chunk
            receipt["elapsed_seconds"] = round(monotonic() - start, 2)
            write_json(OUTPUT, receipt)
            print(f"Completed aggregate chunk {number + 1}/{len(partitions)}", flush=True)
        else:
            receipt["status"] = "complete"
    except Exception as failure:
        receipt.update(status="error", failure_type=type(failure).__name__,
                       failure_location=[f"{Path(frame.filename).name}:{frame.name}:{frame.lineno}"
                                         for frame in extract_tb(failure.__traceback__)[-5:]])
    receipt["elapsed_seconds"] = round(monotonic() - start, 2)
    write_json(OUTPUT, receipt)


if __name__ == "__main__":
    main()
