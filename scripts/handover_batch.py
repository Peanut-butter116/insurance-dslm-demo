"""Prepare new private questions for the existing D2000 inference worker."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


DEMO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "unsloth/Ministral-3-3B-Instruct-2512-bnb-4bit"
BASE_REVISION = "8491af399e7ad92759da849790a5f7e6c2fdfbc4"
DECODING = {"temperature": 0.5, "do_sample": True, "top_p": 1.0, "top_k": 50, "max_new_tokens": 700}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unique(records, key):
    indexed = {r[key]: r for r in records}
    require(len(indexed) == len(records) and all(isinstance(k, str) and k.strip() for k in indexed),
            f"Invalid or duplicate {key}")
    return indexed


def write_rows(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def research(root):
    root = root.resolve()
    require((root / "experiments/core.py").is_file() and (root / "src/rag.py").is_file(),
            "Research checkout is missing experiments/core.py or src/rag.py")
    sys.path.insert(0, str(root))
    from experiments import core
    return core


def private_destination(path, research_root):
    target = path.resolve()
    require(not any(target.is_relative_to(root.resolve()) for root in (DEMO_ROOT, research_root)),
            "Choose a private output directory outside both repositories")
    require(not target.exists(), "Choose a fresh output directory")
    return target


def validate(questions_path, context_rows):
    questions = unique(rows(questions_path), "id")
    require(bool(questions), "No questions supplied")
    require(all(isinstance(q.get("question"), str) and q["question"].strip() and
                q.get("persona", "end_user") in {"end_user", "handler", "buyer"} for q in questions.values()),
            "Questions require non-empty wording and a supported persona")
    contexts = unique(context_rows, "qid")
    require(set(questions) == set(contexts), "Question and context IDs must match exactly")
    for context in contexts.values():
        chunks = context["chunks"]
        require(isinstance(chunks, list) and len(chunks) <= 6, "At most six ordered passages per question")
        unique(chunks, "id")
        for chunk in chunks:
            meta = chunk["meta"]
            require(isinstance(chunk["text"], str) and chunk["text"].strip(), "Passage text is missing")
            require(all(isinstance(meta.get(field), str) and meta[field].strip() for field in
                        ("insurer", "doc_short", "filename", "section_id", "section_title")),
                    "Passage citation metadata is incomplete")
            require(type(meta["page"]) is int and meta["page"] > 0, "Passage page must be a positive integer")
    return questions, contexts


def prepare(args):
    core = research(args.research_root)
    target = private_destination(args.output, args.research_root)
    if args.contexts:
        supplied = rows(args.contexts)
    else:
        require((args.index / "chroma.sqlite3").is_file(), "Expected an existing Chroma directory")
        core.rag.CHROMA_DIR = args.index
        require(core.rag.reranker() is not None, "The original BGE reranker is required")
        supplied = [{"qid": row["id"], "chunks": core.rag.retrieve(row["question"], k=6)}
                    for row in rows(args.questions)]
    questions, contexts = validate(args.questions, supplied)
    tasks = [{"qid": qid, "mode": "openbook", "messages": core.rag.build_messages(
              row["question"], row.get("persona", "end_user"), contexts[qid]["chunks"])}
             for qid, row in questions.items()]
    target.mkdir(parents=True)
    write_rows(target / "tasks.jsonl", tasks)
    write_rows(target / "contexts.jsonl", contexts.values())
    (target / "manifest.json").write_text(json.dumps({
        "scope": "new_dataset", "questions": len(tasks), "tasks_sha256": sha(target / "tasks.jsonl"),
        "contexts_sha256": sha(target / "contexts.jsonl"),
        "passage_source": "supplied_contexts" if args.contexts else "new_retrieval_pool24_top6"
    }, indent=2) + "\n")
    print(f"Prepared {len(tasks)} private tasks")


def verify_bundle(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name in ("tasks", "contexts"):
        require(sha(bundle / f"{name}.jsonl") == manifest[f"{name}_sha256"], f"{name} changed after preparation")
    tasks = unique(rows(bundle / "tasks.jsonl"), "qid")
    contexts = unique(rows(bundle / "contexts.jsonl"), "qid")
    require(len(tasks) == manifest["questions"] and set(tasks) == set(contexts), "Incomplete private dataset")
    require(all(task["mode"] == "openbook" for task in tasks.values()), "Expected RAG tasks")
    return tasks, contexts


def run(args):
    research(args.research_root)
    from cloud.d2000_evaluation import infer

    target = private_destination(args.output, args.research_root)
    verify_bundle(args.bundle)
    receipt = json.loads(args.runtime_receipt.read_text())
    if "inference" in receipt:
        receipt = receipt["inference"]
    settings = receipt["generation_config"]
    require(all(settings[key] == value for key, value in DECODING.items()) and receipt["seed"] == 0,
            "Runtime receipt is not the selected 0.5 experiment")
    require(receipt["adapter_sha256"]["d2000"] == infer.D2000_ADAPTER and
            sha(args.adapter / "adapter_model.safetensors") == infer.D2000_ADAPTER,
            "Adapter does not match the evaluated D2000 weights")
    cfg = json.loads(args.config.read_text())
    require(cfg["models"]["ministral3b"] == {"id": BASE_MODEL, "revision": BASE_REVISION, "class": "mistral3"} and
            cfg["evaluation"] == {"max_new_tokens": 700, "max_total_tokens": 8192,
                                  "do_sample": True, "temperature": 0.5},
            "Use the matched private D2000 configuration")
    (target / "evaluation").mkdir(parents=True)
    for name in ("tasks.jsonl", "contexts.jsonl", "manifest.json"):
        shutil.copy2(args.bundle / name, target / "evaluation" / name)
    shutil.copytree(args.adapter, target / "adapters" / "d2000")
    shutil.copy2(args.config, target / "config.json")
    expected = receipt["group_receipts"]["d2000"]["runtime"]
    (target / "expected_runtime.json").write_text(json.dumps(expected))
    infer.ROOT = target
    try:
        infer.infer("d2000")
        actual = json.loads((target / "predictions/d2000/receipt.json").read_text())
        require(actual["generation_config"] == settings and actual["seed"] == 0 and
                actual["completed"] == len(verify_bundle(args.bundle)[0]),
                "Effective generation settings or coverage differ from the selected run")
    finally:
        shutil.rmtree(target / "adapters")


def inspect(args):
    core = research(args.research_root)
    tasks, contexts = verify_bundle(args.bundle)
    answers = unique(rows(args.responses), "qid")
    require(set(answers) == set(tasks), "Missing or extra prediction IDs")
    abstention = core.load_module("_handover_abstention", "eval/abstention.py")
    totals = {"responses": len(answers), "refusals": 0, "missing_final": 0, "parsed": 0,
              "citations": 0, "citations_resolved": 0,
              "answer_correctness": "unscored", "semantic_support": "unscored"}
    for qid, row in answers.items():
        answer = row["answer"]
        refused = abstention.is_abstention_assertion(answer, abstain_sentence=core.common.ABSTAIN_SENTENCE,
                                                      citation_re=core.common.CITATION_RE)
        citations = core.rag.verify_citations(answer, contexts[qid]["chunks"])
        totals["refusals"] += refused
        totals["missing_final"] += not row["final_answer_present"]
        totals["parsed"] += refused or citations["n_total"] > 0
        totals["citations"] += citations["n_total"]
        totals["citations_resolved"] += citations["n_supported"]
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--questions", type=Path, required=True)
    evidence = prepare_parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--contexts", type=Path)
    evidence.add_argument("--index", type=Path)
    prepare_parser.add_argument("--output", type=Path, required=True)
    run_parser = sub.add_parser("run")
    for key in ("bundle", "runtime-receipt", "adapter", "config", "output"):
        run_parser.add_argument("--" + key, type=Path, required=True)
    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("--bundle", type=Path, required=True)
    inspect_parser.add_argument("--responses", type=Path, required=True)
    args = parser.parse_args()
    try:
        {"prepare": prepare, "run": run, "inspect": inspect}[args.command](args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
