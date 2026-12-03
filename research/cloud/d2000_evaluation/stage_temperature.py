"""Stage the paired temperature comparison in the established private runtime."""
import argparse
import json
from pathlib import Path

from cloud.d2000_evaluation.stage import OWNER, SLUG as BASELINE, stage as stage_inference

SLUG = "d2000-paired-temperature-sft-rag"


def stage(destination, previous=None, previous_step=0, limit=76):
    out = Path(destination)
    stage_inference(out)
    source = (out / "job.py").read_text()
    marker = "    cmd = [python, '-m', 'cloud.d2000_evaluation.infer']"
    baseline = json.loads(Path("reports/d2000_ministral3b_evaluation/evaluation_receipt.json").read_text())["inference"]
    files = {name: Path(name).read_text() for name in (
        "cloud/d2000_evaluation/temperature.py", "cloud/d2000_evaluation/score.py",
        "eval/abstention.py", "eval/abstention_audit.py")}
    source = source[:source.index(marker)].replace(
        "d2000_matched_inference_receipt.json", "temperature_run_receipt.json")
    source += f"""    for name, content in {files!r}.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    expected = code / 'baseline_receipt.json'
    expected.write_text(json.dumps({baseline!r}))
    devices = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')
    phase = 'paired inference'
    subprocess.run([python, '-m', 'cloud.d2000_evaluation.temperature', str(expected),
                    '--previous-step', {str(previous_step)!r}, '--limit', {str(limit)!r}],
                   env=dict(env, CUDA_VISIBLE_DEVICES=devices[0]), cwd=code, check=True)
except Exception as error:
    if not receipt.exists():
        receipt.write_text(json.dumps(dict(status='failed', phase=phase, error=type(error).__name__)))
    raise SystemExit(1) from None
"""
    (out / "job.py").write_text(source)
    meta = json.loads((out / "kernel-metadata.json").read_text())
    slug = SLUG if not previous else f"{SLUG}-resume-{previous_step}"
    meta.update(id=f"{OWNER}/{slug}", title=slug.replace("-", " "), dataset_sources=[],
                kernel_sources=[f"{OWNER}/{BASELINE}", f"{OWNER}/d2000-v4-ministral3b-part-04"])
    if previous:
        meta["kernel_sources"].append(f"{OWNER}/{previous}")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(slug)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination")
    parser.add_argument("--previous")
    parser.add_argument("--previous-step", type=int, default=0)
    parser.add_argument("--limit", type=int, default=76)
    stage(**vars(parser.parse_args()))
