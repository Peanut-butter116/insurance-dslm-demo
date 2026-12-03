"""Stage code-only, private Kaggle jobs for the D2000 replay."""
import argparse
import json
from pathlib import Path

OWNER = "scarletthe0116"
EXPORT = "d2000-v4-ministral3b-export"
DATASETS = [
    f"{OWNER}/uk-motor-qa-d1000-training/1",
    f"{OWNER}/uk-motor-qa-d2000-training/4",
    f"{OWNER}/uk-motor-d1000-models-results/445",
]
DEPS = ["transformers==5.19.0", "tokenizers==0.23.3", "mistral-common==1.13.1",
        "jinja2==3.1.6", "tiktoken==0.14.0", "sentencepiece", "protobuf"]


def stage(destination, segment=None, previous=None, previous_step=None, export_manifest=None):
    staging = Path(destination)
    staging.mkdir(exist_ok=True, parents=True)
    training = segment is not None
    pause = Path("reports/d2000_ministral3b_training/pause_requested")
    if training and pause.exists():
        raise SystemExit("D2000 training continuation is paused pending the owner's instruction.")
    slug = f"d2000-v4-ministral3b-part-{segment:02d}" if training else EXPORT
    key = "train" if training else "export"
    module = "cloud.d2000_training.train" if training else "cloud.d2000_training.prepare"
    names = [
        "experiments/__init__.py", "experiments/core.py", "experiments/prepare_milestone_sft.py",
        "src/common.py", "src/rag.py", "cloud/d2000_training/prepare.py",
    ]
    if training:
        names.extend([
            "cloud/d2000_training/train.py", "cloud/d1000/train_worker.py", "experiments/train.py",
            "experiments/prepare_sft.py", "experiments/reload_check.py", "experiments/six_model_benchmark.py",
        ])
    files = {name: Path(name).read_text() for name in names}
    if training and (not export_manifest or bool(previous) != bool(previous_step)):
        raise ValueError("Training requires the verified export and any prior checkpoint step")
    config = {"name": slug, "segment": segment, "previous": previous,
              "previous_step": previous_step, "export_manifest": export_manifest}
    bootstrap = f"""from pathlib import Path
import json, os, subprocess, sys, traceback, venv
root = Path('/kaggle/working')
receipt = root / 'd2000_{key}_receipt.json'
code = Path('/tmp/d2000_code')
files = {files!r}
settings = {config!r}
stage = 'environment'
try:
    sys.stdout.reconfigure(line_buffering=True)
    for name, content in files.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES') or '0'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=assigned.split(',')[0], HF_HUB_DISABLE_TELEMETRY='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               PYTHONUNBUFFERED='1', PYTHONPATH=str(code))
    virtual = Path('/tmp/d2000_env')
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(virtual)
    python = str(virtual / 'bin' / 'python')
    pip = [python, '-m', 'pip', 'install']
    with (root / 'dependency_install.log').open('w') as log:
        def install(deps, *extra):
            subprocess.run(pip + list(extra) + deps, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        if {training!r}:
            install(['torch==2.11.0+cu128','torchvision==0.26.0+cu128','torchaudio==2.11.0+cu128'],
                    '--index-url', 'https://download.pytorch.org/whl/cu128')
        install({(DEPS + (["peft==0.21.2", "bitsandbytes==0.50.2", "accelerate==1.15.0"] if training else []))!r})
    stage = 'private_run'
    subprocess.run([python, '-m', {module!r}, json.dumps(settings)], cwd=code, env=env, check=True)
except Exception as error:
    if not receipt.exists():
        stack = traceback.extract_tb(error.__traceback__)
        receipt.write_text(json.dumps(dict(status='failed', stage=stage, error=type(error).__name__,
                                          location=stack[-1].lineno)))
    raise SystemExit(1) from None
"""
    (staging / "job.py").write_text(bootstrap)
    attached = [f"{OWNER}/{EXPORT}"] + ([f"{OWNER}/{previous}"] if previous else [])
    metadata = {
        "id": f"{OWNER}/{slug}", "title": slug.replace("-", " "), "code_file": "job.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_internet": True, "enable_tpu": False, "enable_gpu": training,
        "dataset_sources": [] if training else DATASETS,
        "kernel_sources": attached if training else [], "competition_sources": [], "model_sources": [],
        "docker_image_pinning_type": "original",
    }
    if training:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    (staging / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination")
    parser.add_argument("--segment", type=int)
    parser.add_argument("--previous")
    parser.add_argument("--previous-step", type=int)
    parser.add_argument("--export-manifest")
    stage(**vars(parser.parse_args()))
