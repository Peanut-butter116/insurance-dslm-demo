"""Build the offline run with the source-topic notebook's CPU wheel bootstrap."""
import argparse
import json
from pathlib import Path

from cloud.d2000_evaluation.stage_score import FILES

SLUG = "d2000-qwen-postcheck"
REPORTS = Path("reports/d2000_ministral3b_evaluation")
TOPICS = REPORTS.parent / "d1000_d2000_distribution_audit"
OWNER = "scarletthe0116"


def stage(destination, topic_notebook, resume_source):
    destination.mkdir(parents=True, exist_ok=True)
    module = "cloud/d2000_evaluation"
    names = (*FILES, *(f"{module}/{name}.py" for name in
            ("temperature", "evidence_grade", "jev_postcheck", "qwen_postcheck", "qwen_postcheck_report")))
    files = {name: Path(name).read_text() for name in names}
    files.update({name: (TOPICS / name).read_text() for name in
                  ("audit.py", "topic_audit.py", "topic_closed_choice.py",
                   "offline_classifier_smoke.py", "classifier-cpu-cp313.lock")})
    files["QWEN_POSTCHECK_PROMPT.md"] = (REPORTS / "QWEN_POSTCHECK_PROMPT.md").read_text()
    settings = {key: json.loads((REPORTS / fname).read_text()) for key, fname in (
        ("baseline", "decision_baseline_receipt.json"), ("audit", "shared_correctness_receipt.json"),
        ("temperature", "paired_temperature_receipt.json"),
    )}
    settings["inference"] = json.loads((REPORTS / "evaluation_receipt.json").read_text())["inference"]
    files["launch.py"] = f"""import json
from pathlib import Path
import traceback

from cloud.d2000_evaluation import qwen_postcheck as job
settings = {settings!r}
try:
    job.grader.STATE.mkdir(exist_ok=True)
    (job.grader.STATE / 'pins.json').write_text(json.dumps(
        {{key: settings[key] for key in ('inference','temperature')}}))
    job.main(settings)
except Exception as exc:
    job.RECEIPT.write_text(json.dumps({{
        'status':'failed', 'type': type(exc).__name__,
        'trace': [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)],
    }}))
"""
    text = topic_notebook.read_text()
    bootstrap = text[text.index("WHEELHOUSE_ID ="):].replace("blinded_refusal_review_receipt.json", "qwen_postcheck_receipt.json")
    bootstrap = bootstrap.replace("blinded_refusal_review.py", "launch.py").replace("assistant_target_behaviour", "qwen_postcheck")
    bootstrap = bootstrap.replace("        (scratch / name).write_text(content)",
                                  "        (scratch / name).parent.mkdir(parents=True, exist_ok=True)\n"
                                  "        (scratch / name).write_text(content)")
    (destination / "job.py").write_text(f"CONTENTS = {files!r}\n" + bootstrap)
    metadata = {
        "id": f"{OWNER}/{SLUG}", "title": SLUG.replace("-", " "), "code_file": "job.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_tpu": False, "enable_internet": False, "competition_sources": [],
        "dataset_sources": [f"{OWNER}/motor-source-classifier-cp313-wheelhouse"],
        "model_sources": ["qwen-lm/qwen2.5/Transformers/1.5b-instruct/1"],
        "kernel_sources": [f"{OWNER}/{name}" for name in (
            "d2000-matched-temperature-evaluation", "d2000-paired-temperature-sft-rag",
            "d2000-decision-model-baseline", "d2000-shared-temperature-correctness")],
    }
    if resume_source:
        metadata["kernel_sources"].append(resume_source)
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("topic_notebook", type=Path)
    parser.add_argument("--resume-source")
    args = parser.parse_args()
    stage(args.destination, args.topic_notebook, args.resume_source)
