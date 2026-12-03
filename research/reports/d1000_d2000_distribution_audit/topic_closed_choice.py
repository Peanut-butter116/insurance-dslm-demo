"""Private, aggregate-only topic audit using restricted next-token scores."""
from collections import Counter
import json
import os
from pathlib import Path
import re
from time import monotonic
from traceback import extract_tb

from audit import sha, write_json
from offline_classifier_smoke import (DEFAULT_MODEL, MODEL_FILES, MODEL_INPUT, WEIGHT_BYTES,
                                     compatible_host, inspect_packages)
from topic_audit import (CHUNK_SIZE, GROUPS, HERE, common_prefix, source_questions,
                         topics as previous_topics)

OUTPUT = Path("/kaggle/working/topic_closed_choice_receipt.json")
PROMPT_FILE = HERE / "TOPIC_PROMPT_CLOSED_CHOICE.md"
PROMPT_VERSION = "motor-topic-closed-choice-v2"
BATCH_SIZE = 32
FAIL = "classification_failed"


def choices(prompt):
    return dict(re.findall(r"^([A-K]) ([a-z_]+) — ", prompt, re.MULTILINE))


def render(tokenizer, prompt, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
        add_generation_prompt=True, tokenize=False,
    )


def appended_tokens(tokenizer, prompt_text, answer_text):
    initial = tokenizer.encode(prompt_text, add_special_tokens=False)
    full = tokenizer.encode(prompt_text + answer_text, add_special_tokens=False)
    if full[:len(initial)] != initial:
        return None
    return full[len(initial):]


def verify_answer_position(tokenizer, prompt_text, codes):
    for separator in ("", " "):
        ids = [appended_tokens(tokenizer, prompt_text, separator + code) for code in codes]
        if any(tokens is None or len(tokens) != 1 for tokens in ids):
            continue
        token_ids = dict(zip(codes, (tokens[0] for tokens in ids), strict=True))
        if len(set(token_ids.values())) == len(codes) and not (
            set(token_ids.values()) & set(tokenizer.all_special_ids)
        ):
            return separator, token_ids
    raise ValueError("No distinct single-token A–K representation at the assistant boundary.")


def previous_token_review(tokenizer, question):
    prompt = (HERE / "TOPIC_PROMPT.md").read_text()
    rendered = render(tokenizer, prompt, question)
    candidates = {}
    for label in previous_topics(prompt):
        variants = {repr(space): appended_tokens(tokenizer, rendered, space + label) for space in ("", " ")}
        candidates[label] = {space: len(ids) if ids is not None else None for space, ids in variants.items()}
    return {"initial_cap": 16, "retry_cap": 32, "contextual_label_token_counts": candidates,
            "parser_input": "Only tokens generated after the prompt", "failure_cause": "unknown"}


class ClosedJudge:
    def __init__(self, prompt, questions, mapping, receipt, *, receipt_path=OUTPUT, review_previous=True):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.cache_utils import DynamicCache

        self.torch, self.cache_class = torch, DynamicCache
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        path = Path("/kaggle/input/models") / MODEL_INPUT
        if not path.is_dir():
            path = DEFAULT_MODEL
        if not all((path / name).is_file() for name in MODEL_FILES) or (
            path / "model.safetensors").stat().st_size != WEIGHT_BYTES:
            raise ValueError("Pinned local model mount is incomplete.")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                  trust_remote_code=False, use_fast=True)
        rendered = {i: render(tokenizer, prompt, question) for i, (_, question) in enumerate(questions)
                    if isinstance(question, str) and question.strip()}
        first = next(iter(rendered))
        # The special role token isolates the assistant header from all question text.
        # Verify that every rendered prompt ends at the same answer position.
        header = "<|im_start|>assistant\n"
        if any(not text.endswith(header) for text in rendered.values()):
            raise ValueError("Assistant answer boundary differs within the source union.")
        separator, token_ids = verify_answer_position(tokenizer, rendered[first], tuple(mapping))
        receipt["candidate_verification"] = {
            "assistant_header": header, "continuation_prefix": separator, "token_ids": token_ids,
            "token_count_per_code": 1, "distinct": True,
            "assistant_boundary_rows_verified": len(rendered),
        }
        if review_previous:
            receipt["previous_generation_review"] = previous_token_review(tokenizer, questions[first][1])
        cpu_flags = set(Path("/proc/cpuinfo").read_text().split())
        dtype = torch.bfloat16 if cpu_flags & {"avx512_bf16", "amx_bf16"} else torch.float32
        receipt["scoring"]["dtype"] = str(dtype).removeprefix("torch.")
        write_json(receipt_path, receipt)
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                    trust_remote_code=False, use_safetensors=True,
                                                    dtype=dtype).eval()
        self.categories = tuple(mapping.values())
        self.model = model.model
        self.pad = tokenizer.pad_token_id
        inputs = tokenizer(list(rendered.values()), add_special_tokens=False)["input_ids"]
        prefix = common_prefix(inputs)
        self.prefix_len = len(prefix)
        if not prefix or any(len(seq) <= len(prefix) for seq in inputs):
            raise ValueError("Cannot safely split the shared prefix.")
        self.tails = {i: seq[len(prefix):] for i, seq in zip(rendered, inputs, strict=True)}
        with torch.inference_mode():
            self.weight = model.lm_head.weight[list(token_ids.values())].contiguous()
            bias = model.lm_head.bias
            self.bias = bias[list(token_ids.values())].contiguous() if bias is not None else None
            out = self.model(input_ids=torch.tensor([prefix]), use_cache=True)
            self.prefix_cache = out.past_key_values.to_legacy_cache()

    def score(self, indexes):
        torch = self.torch
        tails = [self.tails[i] for i in indexes]
        width = max(map(len, tails))
        padding = [width - len(seq) for seq in tails]
        ids = torch.tensor([[self.pad] * pad + seq for pad, seq in zip(padding, tails)])
        mask = torch.tensor([[1] * self.prefix_len + [0] * pad + [1] * len(seq)
                             for pad, seq in zip(padding, tails)])
        position = (mask.cumsum(dim=-1) - 1).clamp_min(0)[:, -width:]
        with torch.inference_mode():
            cache = self.cache_class.from_legacy_cache(tuple(
                (k.repeat(len(tails), 1, 1, 1), v.repeat(len(tails), 1, 1, 1))
                for k, v in self.prefix_cache))
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=position,
                             past_key_values=cache, use_cache=False)
            # Selected rows of the output head yield the 11 actual next-token logits.
            values = torch.nn.functional.linear(out.last_hidden_state[:, -1, :], self.weight, self.bias)
            valid = values.isfinite().all(dim=-1).tolist()
            return [self.categories[index] if ok else FAIL
                    for index, ok in zip(values.argmax(dim=-1).tolist(), valid, strict=True)]


def count_chunk(judge, questions, indexes, labels):
    counts = {group: dict.fromkeys(labels, 0) for group in GROUPS}
    input_failures = dict.fromkeys(GROUPS, 0)
    inference_failures = dict.fromkeys(GROUPS, 0)
    valid = []
    for i in indexes:
        if i in judge.tails:
            valid.append(i)
        else:
            group = questions[i][0]
            counts[group][FAIL] += 1
            input_failures[group] += 1
    valid.sort(key=lambda i: len(judge.tails[i]))
    for start in range(0, len(valid), BATCH_SIZE):
        batch = valid[start:start + BATCH_SIZE]
        try:
            predictions = judge.score(batch)
        except RuntimeError:
            predictions = []
            for index in batch:
                try:
                    predictions.extend(judge.score([index]))
                except RuntimeError:
                    predictions.append(FAIL)
        for index, label in zip(batch, predictions, strict=True):
            group = questions[index][0]
            counts[group][label] += 1
            inference_failures[group] += label == FAIL
    return {"counts": counts, "input_failures": input_failures, "inference_failures": inference_failures}


def verify_chunk(chunk, expected, labels):
    for group in GROUPS:
        counts = chunk["counts"][group]
        failures = chunk["input_failures"][group] + chunk["inference_failures"][group]
        if set(counts) != set(labels) or any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("Invalid aggregate topic counts.")
        if sum(counts.values()) != expected[group] or failures != counts[FAIL]:
            raise ValueError("Chunk totals do not reconcile.")


def main():
    start = monotonic()
    inventory = inspect_packages()
    prompt = PROMPT_FILE.read_text()
    mapping = choices(prompt)
    if tuple(mapping) != tuple("ABCDEFGHIJK") or tuple(mapping.values()) != previous_topics(
        (HERE / "TOPIC_PROMPT.md").read_text()
    ):
        raise ValueError("Closed-choice mapping does not match the previous codebook.")
    receipt = {"scope": "closed_choice_source_topics", "status": "starting", "model": MODEL_INPUT,
               "prompt_version": PROMPT_VERSION, "prompt_sha256": sha(PROMPT_FILE),
               "code_to_topic": mapping, "scoring": {"method": "argmax of 11 next-token logits",
                                                     "batch_size": BATCH_SIZE, "threads": 4},
               "chunk_size": CHUNK_SIZE, "source_versions": {"D1000": 1, "D2000": 4},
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
        labels = (*mapping.values(), FAIL)
        partitions = [range(i, min(len(questions), i + CHUNK_SIZE))
                      for i in range(0, len(questions), CHUNK_SIZE)]
        receipt["status"] = "running"
        judge = ClosedJudge(prompt, questions, mapping, receipt)
        prior_path = HERE / "prior_closed_choice_receipt.json"
        if prior_path.exists():
            prior = json.loads(prior_path.read_text())
            for key in ("model", "prompt_sha256", "chunk_size", "scoring", "source_versions",
                        "expected", "candidate_verification"):
                if prior[key] != receipt[key]:
                    raise ValueError("Prior receipt does not match closed-choice pins.")
            for number, chunk in prior["chunks"].items():
                if number not in {str(i) for i in range(len(partitions))}:
                    raise ValueError("Unknown chunk ordinal.")
                verify_chunk(chunk, Counter(questions[i][0] for i in partitions[int(number)]), labels)
                receipt["chunks"][number] = chunk
        for number, indexes in enumerate(partitions):
            if str(number) in receipt["chunks"]:
                continue
            if monotonic() - start > 7200 and receipt["chunks"]:
                receipt["status"] = "partial"
                break
            chunk = count_chunk(judge, questions, indexes, labels)
            verify_chunk(chunk, Counter(questions[i][0] for i in indexes), labels)
            receipt["chunks"][str(number)] = chunk
            receipt["elapsed_seconds"] = round(monotonic() - start, 2)
            write_json(OUTPUT, receipt)
            print(f"Completed aggregate topic chunk {number + 1}/{len(partitions)}", flush=True)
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
