"""Build a notebook whose saved output is available only in private Kaggle."""
import json
from pathlib import Path
import sys

from cloud.d2000_evaluation.stage_score import FILES

SLUG = "d2000-private-test-set-browser"


def stage(destination):
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    files = {name: Path(name).read_text() for name in (*FILES,
        "cloud/d2000_evaluation/temperature.py", "cloud/d2000_evaluation/test_set_browser.py")}
    anchor = json.loads(Path("reports/d2000_ministral3b_evaluation/evaluation_receipt.json").read_text())["inference"]
    source = f"""import json
from pathlib import Path
import sys
import traceback
from html import escape
from IPython.display import HTML, display

files = {files!r}
expected = {anchor!r}
code = Path('/tmp/test_set_browser_code')
for name, content in files.items():
    path = code / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
sys.path.insert(0, str(code))
from cloud.d2000_evaluation.test_set_browser import build, RECEIPT

try:
    page = build(expected)
    frame = '<iframe title="Test set (76)" width="100%" height="780" sandbox="allow-scripts" srcdoc="' + escape(page, quote=True) + '"></iframe>'
    display(HTML(frame))
except Exception as error:
    RECEIPT.write_text(json.dumps({{
        'status':'failed', 'error':type(error).__name__,
        'location':[(Path(x.filename).name,x.lineno) for x in traceback.extract_tb(error.__traceback__)],
    }}))
    raise RuntimeError('Private collection build failed. Check aggregate receipt.') from None
"""
    notebook = {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"cell_type": "code", "id":"build-review", "execution_count":None, "metadata": {},
                   "outputs": [], "source": source.splitlines(keepends=True)}]}
    (directory/"review.ipynb").write_text(json.dumps(notebook))
    metadata = {"id":f"scarletthe0116/{SLUG}", "title":"D2000 Private Test Set Browser", "language":"python",
        "kernel_type":"notebook", "code_file":"review.ipynb", "is_private":True, "enable_internet":False,
        "enable_gpu":False, "dataset_sources":[], "competition_sources":[],
        "kernel_sources":["scarletthe0116/d2000-matched-temperature-evaluation",
                          "scarletthe0116/d2000-decision-model-baseline"]}
    (directory/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2))


if __name__ == "__main__":
    stage(sys.argv[1])
