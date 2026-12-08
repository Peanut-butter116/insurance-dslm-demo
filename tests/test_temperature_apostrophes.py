"""Exercise the actual temperature metric's refusal predicate."""
import os
from pathlib import Path
import subprocess
import sys


def test_temperature_apostrophe_sensitivity():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", """
from cloud.d2000_evaluation.temperature import detects_refusal
from experiments import core
d = core.load_module('_test_temperature_abstention', 'eval/abstention.py')
ascii_text = core.common.ABSTAIN_SENTENCE
assert "'" in ascii_text
assert detects_refusal(ascii_text, d)
for punctuation in ('\\u2018', '\\u2019'):
    variant = ascii_text.replace("'", punctuation)
    assert not detects_refusal(variant, d)
    assert detects_refusal(variant, d, normalize_apostrophes=True)
    assert not detects_refusal(variant + ' The excess is £250.', d, normalize_apostrophes=True)
"""], cwd=root / "research", env={**os.environ, "PYTHONPATH": "."}, check=True)
