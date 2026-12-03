"""Stage the private matched-temperature inference job with no scoring services."""
import json
from pathlib import Path
import sys

from cloud.d2000_training.stage import DEPS

OWNER = "scarletthe0116"
SLUG = "d2000-matched-temperature-evaluation"


def stage(destination):
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    names = ("cloud/d2000_evaluation/infer.py", "cloud/d2000_training/prepare.py", "experiments/__init__.py",
             "experiments/core.py", "experiments/prepare_milestone_sft.py", "experiments/six_model_benchmark.py",
             "src/common.py", "src/rag.py")
    files = {name: Path(name).read_text() for name in names}
    deps = DEPS + ["peft==0.21.2", "bitsandbytes==0.50.2", "accelerate==1.15.0"]
    source = f"""import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import venv

files = {files!r}
deps = {deps!r}
work = Path('/kaggle/working')
receipt = work / 'd2000_matched_inference_receipt.json'
code = Path('/tmp/matched_inference_code')
phase = 'environment'
env = dict(os.environ, PYTHONPATH=str(code), HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
           HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
try:
    for name, content in files.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    virtual = Path('/tmp/matched_inference_env')
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(virtual)
    python = str(virtual / 'bin/python')
    pip = [python, '-m', 'pip', 'install']
    with (work / 'dependency_install.log').open('w') as log:
        subprocess.run(pip + ['torch==2.11.0+cu128', 'torchvision==0.26.0+cu128', 'torchaudio==2.11.0+cu128',
                              '--index-url', 'https://download.pytorch.org/whl/cu128'],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        subprocess.run(pip + deps, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    cmd = [python, '-m', 'cloud.d2000_evaluation.infer']
    phase = 'prepare'
    subprocess.run(cmd + [phase], env=env, cwd=code, check=True)
    devices = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1').split(',')
    if len(devices) < 2:
        for group in ('base', 'd1000', 'd2000'):
            phase = group
            subprocess.run(cmd + [group], env=dict(env, CUDA_VISIBLE_DEVICES=devices[0]), cwd=code, check=True)
    else:
        phase = 'parallel inference'
        second = subprocess.Popen(cmd + ['d2000'], env=dict(env, CUDA_VISIBLE_DEVICES=devices[1]), cwd=code)
        try:
            for group in ('base', 'd1000'):
                subprocess.run(cmd + [group], env=dict(env, CUDA_VISIBLE_DEVICES=devices[0]), cwd=code, check=True)
        finally:
            code_return = second.wait()
        if code_return:
            raise RuntimeError('D2000 inference worker stopped')
    phase = 'verify coverage'
    subprocess.run(cmd + ['finish'], env=env, cwd=code, check=True)
except Exception as error:
    receipt.write_text(json.dumps(dict(status='failed', phase=phase, error=type(error).__name__)))
    raise SystemExit(1) from None
"""
    (out / "job.py").write_text(source)
    meta = {"id": f"{OWNER}/{SLUG}", "title": SLUG.replace("-", " "), "code_file": "job.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_internet": True,
            "enable_tpu": False, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/uk-motor-d1000-models-results/445"],
            "kernel_sources": [f"{OWNER}/d2000-v4-ministral3b-part-04"],
            "competition_sources": [], "docker_image_pinning_type": "original"}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    stage(sys.argv[1])
