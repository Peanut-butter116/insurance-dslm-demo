"""Stage public judge weights and evaluate only inside private Kaggle."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation.private_judge import MODEL, REVISION
from cloud.d2000_evaluation.stage import OWNER, SLUG as INFERENCE
from cloud.d2000_evaluation.stage_score import FILES

SLUG = "d2000-matched-private-judge"


def stage(directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    names = FILES + ("cloud/d2000_evaluation/private_judge.py", "cloud/d1000/judge_recovery.py")
    files = {name: Path(name).read_text() for name in names}
    bootstrap = f"""import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import venv

work = Path('/kaggle/working')
receipt = work / 'd2000_private_judge_receipt.json'
files = {files!r}
code = Path('/tmp/d2000_private_judge_code')
state = Path('/tmp/d2000_private_judge')
phase = 'environment'
env = dict(os.environ, PYTHONPATH=str(code), PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
           HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HOME='/tmp/d2000_hf_cache')
try:
    for name, content in files.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    virt = Path('/tmp/d2000_private_judge_env')
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(virt)
    python = str(virt / 'bin/python')
    pip = [python, '-m', 'pip', 'install']
    with (work / 'dependency_install.log').open('w') as log:
        subprocess.run(pip + ['torch==2.11.0+cu128', 'torchvision==0.26.0+cu128', 'torchaudio==2.11.0+cu128',
                              '--index-url', 'https://download.pytorch.org/whl/cu128'],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        subprocess.run(pip + ['transformers==5.19.0','accelerate==1.15.0','bitsandbytes==0.50.2',
                              'tokenizers==0.23.3','jsonschema','jinja2==3.1.6','lm-format-enforcer==0.11.3'],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    phase = 'public_weights'
    state.mkdir()
    download = "from huggingface_hub import snapshot_download; snapshot_download(repo_id={MODEL!r}, revision={REVISION!r}, local_dir='/tmp/d2000_private_judge/checkpoint', allow_patterns=['*.json','*.jinja','*.safetensors'])"
    subprocess.run([python, '-c', download], env=env, cwd=code, check=True)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    devices = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1').split(',')
    if len(devices) < 2:
        raise RuntimeError('Two isolated T4 devices are required')
    cmd = [python, '-m', 'cloud.d2000_evaluation.private_judge']
    phase = 'fictional_calibration'
    subprocess.run(cmd + ['calibrate'], env=dict(env, CUDA_VISIBLE_DEVICES=devices[0]), cwd=code, check=True)
    calibration = json.loads((work / 'private_calibration_receipt.json').read_text())
    if calibration['status'] == 'calibrated':
        phase = 'private_packets'
        subprocess.run(cmd + ['prepare'], env=env, cwd=code, check=True)
        jobs = [subprocess.Popen(cmd+['worker', str(i)], env=dict(env, CUDA_VISIBLE_DEVICES=devices[i]), cwd=code)
                for i in range(2)]
        phase = 'private_judging'
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError('Private judge worker stopped')
        phase = 'aggregate'
        subprocess.run(cmd + ['finish'], env=env, cwd=code, check=True)
    else:
        receipt.write_text(json.dumps(calibration))
except Exception as error:
    frames = traceback.extract_tb(error.__traceback__)
    receipt.write_text(json.dumps(dict(status='failed', phase=phase, error=type(error).__name__,
                                       location=frames[-1].lineno)))
    raise SystemExit(1) from None
"""
    (out / "job.py").write_text(bootstrap)
    metadata = {"id": f"{OWNER}/{SLUG}", "title": SLUG.replace("-", " "), "code_file": "job.py",
                "language": "python", "kernel_type": "script", "is_private": True, "enable_internet": True,
                "enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{OWNER}/{INFERENCE}"]}
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    stage(sys.argv[1])
