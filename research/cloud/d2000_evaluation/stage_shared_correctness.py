"""Stage the private correctness-only review of previously saved answers."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation.stage_evidence import stage as stage_evidence

SLUG = "d2000-shared-temperature-correctness"


def stage(destination, original_receipt, catchup_receipt):
    root = Path(destination)
    stage_evidence(root)
    path = root / "job.py"
    source = path.read_text().split("    cmd = [python, '-m', 'cloud.d2000_evaluation.evidence_grade']")[0]
    source = source.replace("receipt = work / 'evidence_grade_receipt.json'",
                            "receipt = work / 'shared_correctness_receipt.json'")
    files = {str(path): path.read_text() for path in (
        Path("cloud/d2000_evaluation/shared_correctness.py"),
        Path("cloud/d2000_evaluation/shared_correctness_report.py"),
    )}
    anchors = {"original": json.loads(Path(original_receipt).read_text()),
               "catchup": json.loads(Path(catchup_receipt).read_text())}
    source += f"""    for name, content in {files!r}.items():
        (code / name).write_text(content)
    (state / 'review_pins.json').write_text(json.dumps({anchors!r}))
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    phase = 'verify frozen inputs and run blinded second automated assessment'
    subprocess.run([python, '-m', 'cloud.d2000_evaluation.shared_correctness'], env=env, cwd=code, check=True)
    phase = 'private catch-up report'
    directory = work / 'private_correctness_review'
    subprocess.run([python, '-m', 'cloud.d2000_evaluation.shared_correctness_report', str(receipt),
                    str(directory / 'shared_correctness_catch_up.md'), '--private-examples',
                    str(directory / 'review_examples.json')], env=env, cwd=code, check=True)
except Exception as error:
    receipt.write_text(json.dumps(dict(status='failed', phase=phase, error=type(error).__name__)))
    raise SystemExit(1) from None
"""
    path.write_text(source)
    path = root / "kernel-metadata.json"
    metadata = json.loads(path.read_text())
    metadata.update(id=f"scarletthe0116/{SLUG}", title=SLUG.replace("-", " "))
    metadata["kernel_sources"].extend([
        "scarletthe0116/d2000-paired-temperature-evidence-regrade",
        "scarletthe0116/d2000-paired-evidence-catch-up",
    ])
    path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    stage(*sys.argv[1:])
