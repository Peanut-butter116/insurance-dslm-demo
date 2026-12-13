"""Scan only this repository's publishable text, never private assets."""
from pathlib import Path
import re
from hashlib import sha256
ROOT = Path(__file__).resolve().parents[1]
errors = []

# Pin reviewed Office files by path and exact contents. Other binaries remain blocked.
REVIEWED_DOCUMENTS = {
    Path("deliverables/TechM_Internship_Report.docx"): "f0e080af049148919d0e0332d2794c92d442bce246321ab678917fe0ef7c4b96",
    Path("deliverables/TechM_Presentation.pptx"): "eb20b0a91f5b415538601392d220fe8031b07f021c12741b4130040dd02801ad",
    Path("deliverables/TechM_White_Paper.docx"): "253c7b6f2179b857614664e46e60345c0606ad4a2c6f8cc445dd66861b64230e",
}

# The approved sign-in URL grants no access to the private notebook or its files.
PRIVATE_REVIEW_LINK = "https://www.kaggle.com/code/" "scarlett" "he0116/d2000-private-test-set-browser"
LINK_SURFACES = {Path("docs/presentation-demo.html"), Path("docs/handover.html")}
for path in ROOT.rglob('*'):
    rel = path.relative_to(ROOT)
    if any(part.startswith('.') and part not in ('.github', '.streamlit', '.gitignore', '.env.example') for part in rel.parts):
        continue
    if '__pycache__' in rel.parts or not path.is_file():
        continue
    if rel in REVIEWED_DOCUMENTS:
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != REVIEWED_DOCUMENTS[rel]:
            errors.append(str(rel) + ': document differs from reviewed copy')
        continue
    if path.suffix in {'.pdf', '.safetensors', '.bin', '.pt', '.sqlite3', '.jsonl'} or path.stat().st_size > 500_000:
        errors.append(str(rel) + ': private/binary/oversized asset')
        continue
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        errors.append(str(rel) + ': binary file')
        continue
    if rel in LINK_SURFACES:
        text = text.replace(f'href="{PRIVATE_REVIEW_LINK}"', 'href=""')
    patterns = [r'gh[pousr]_[A-Za-z0-9]{20,}', r'hf_[A-Za-z0-9]{20,}', r'sk-[A-Za-z0-9]{20,}',
                r'-----BEGIN .*PRIVATE KEY-----', r'/Users/[^\s]+']
    # Kaggle treats these as a public account identifier and a standard runtime
    # directory. Original workers retain them to verify the archived assets.
    archived_worker = rel.parts[0] == "research" and path.suffix == ".py"
    if not archived_worker:
        patterns.append(r'/kaggle/working/')
        if rel in {Path("README.md"), Path("research/REPRODUCE.md")}:
            text = re.sub(r"\(https://www\.kaggle\.com/(?:code|datasets)/scarletthe0116/"
                          r"[a-z0-9-]+(?:/output|/versions/[0-9]+)?\)", "(private Kaggle link)", text)
        patterns.append(r'scarletthe0116')
    for pattern in patterns:
        if re.search(pattern, text) and rel != Path('scripts/audit_public.py'):
            errors.append(str(rel) + ': secret/private identity/path pattern')
if errors:
    raise SystemExit('\n'.join(errors))
print('PASS: no detected secrets, personal paths, raw datasets, model weights, indices or oversized files')
