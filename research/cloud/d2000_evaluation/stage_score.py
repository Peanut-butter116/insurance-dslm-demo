"""Package the frozen scorer for a CPU-only, offline Kaggle job."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation.stage import OWNER, SLUG

FILES = (
    "cloud/d2000_evaluation/score.py", "cloud/d2000_evaluation/infer.py", "cloud/d2000_training/prepare.py",
    "cloud/d1000/judging.py", "cloud/d1000/export.py", "cloud/single_judge_fast/reporting.py",
    "cloud/single_judge_fast/protocol.py", "experiments/__init__.py", "experiments/core.py",
    "experiments/prepare_milestone_sft.py", "experiments/six_model_benchmark.py",
    "eval/abstention.py", "eval/abstention_audit.py", "eval/semantic_judge.py", "eval/semantic_fixtures.py",
    "eval/judge_span_ids.py", "scripts/run_semantic_judge.py", "src/common.py", "src/rag.py",
)


def stage(destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    files = {name: Path(name).read_text() for name in FILES}
    program = f"""from pathlib import Path
import sys

files = {files!r}
code = Path('/tmp/d2000_evaluation_score')
for name, source in files.items():
    path = code / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
sys.path.insert(0, str(code))
import runpy
runpy.run_module('cloud.d2000_evaluation.score', run_name='__main__')
"""
    slug = "d2000-matched-temperature-metrics"
    meta = {"id": f"{OWNER}/{slug}", "title": slug.replace("-", " "), "code_file": "job.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": False,
            "enable_tpu": False, "enable_gpu": False, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{OWNER}/{SLUG}"], "docker_image_pinning_type": "original"}
    (out / "job.py").write_text(program)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    stage(sys.argv[1])
