"""Stage the private matched semantic review with no hosted judge API."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation import evidence_grade, private_judge
from cloud.d2000_evaluation.stage_private import stage as base_stage

SLUG = "d2000-paired-temperature-evidence-review"


def stage(destination, original_grade=None):
    root=Path(destination)
    base_stage(root)
    job=root/"job.py"
    source=job.read_text()
    end=source.index("    cmd = [python, '-m', 'cloud.d2000_evaluation.private_judge']")
    source=source[:end].replace("d2000_private_judge_receipt.json","evidence_grade_receipt.json")
    source=source.replace("/tmp/d2000_private_judge/checkpoint","/tmp/d2000_evidence_review/checkpoint")
    source=source.replace("Path('/tmp/d2000_private_judge')","Path('/tmp/d2000_evidence_review')")
    source=source.replace(private_judge.MODEL,evidence_grade.MODEL).replace(private_judge.REVISION,evidence_grade.REVISION)
    files={name:Path(name).read_text() for name in ["cloud/d2000_evaluation/evidence_grade.py",
                                                    "cloud/d2000_evaluation/temperature.py"]}
    reports=Path("reports/d2000_ministral3b_evaluation")
    pins={"inference":json.loads((reports/"evaluation_receipt.json").read_text())["inference"],
          "temperature":json.loads((reports/"paired_temperature_receipt.json").read_text())}
    original = json.loads(Path(original_grade).read_text()) if original_grade else None
    source+=f"""    for name, content in {files!r}.items():
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (state/'pins.json').write_text(json.dumps({pins!r}))
    cmd = [python, '-m', 'cloud.d2000_evaluation.evidence_grade']
"""
    if original:
        source+=f"""    phase = 'retry previous grading memory failures'
    (state/'original_grade_receipt.json').write_text(json.dumps({original!r}))
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    subprocess.run(cmd+['memory-retry'], env=env, cwd=code, check=True)
"""
    else:
        source+="""\
    phase = 'pin verification'
    subprocess.run(cmd+['verify'], env=env, cwd=code, check=True)
    phase = 'synthetic calibration'
    subprocess.run(cmd+['calibrate'], env=dict(env, CUDA_VISIBLE_DEVICES=devices[0]), cwd=code, check=True)
    calibration = json.loads((work/'evidence_calibration.json').read_text())
    if any(calibration['qualified_dimensions'].values()):
        phase = 'blinded assessment'
        workers = [subprocess.Popen(cmd+['worker',str(i)],env=dict(env,CUDA_VISIBLE_DEVICES=devices[i]),cwd=code) for i in range(2)]
        codes = [worker.wait() for worker in workers]
        if any(codes):
            raise RuntimeError('Private assessment worker stopped')
        phase = 'aggregate and private review'
        subprocess.run(cmd+['finish'],env=env,cwd=code,check=True)
    else:
        receipt.write_text(json.dumps(dict(status='calibration_failed', calibration=calibration)))
"""
    source+="""\
except Exception as error:
    receipt.write_text(json.dumps(dict(status='failed',phase=phase,error=type(error).__name__)))
    raise SystemExit(1) from None
"""
    job.write_text(source)
    meta_path=root/"kernel-metadata.json"
    meta=json.loads(meta_path.read_text())
    slug = "d2000-paired-temperature-evidence-regrade" if original else SLUG
    meta.update(id=f"scarletthe0116/{slug}",title=slug.replace("-"," "))
    meta["kernel_sources"].append("scarletthe0116/d2000-paired-temperature-sft-rag")
    if original:
        meta["kernel_sources"].append(f"scarletthe0116/{SLUG}")
    meta_path.write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    stage(*sys.argv[1:])
