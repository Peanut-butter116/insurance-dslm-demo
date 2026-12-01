# UK Motor Insurance — Small Language Model Research Demo

Tech Mahindra Makers Lab | Policy-grounded question answering

[Open the public demo](https://peanut-butter116.github.io/insurance-dslm-demo/) · [User and deployment manual](https://peanut-butter116.github.io/insurance-dslm-demo/handover.html)

The GitHub Pages site shows prepared public examples. Choose the courtesy-car question to inspect cited AXA information, or the motorbike-hire question to see an insufficient-evidence refusal. The website checks for matching saved wording locally.

The research handover uses D2000 Ministral‑3B SFT + RAG at generation temperature 0.5 with the Qwen filter disabled. The private batch workflow and the public examples have separate inputs. The manual explains how to deploy a copy, validate a new dataset and use the existing D2000 worker in private Kaggle.

## Development verification

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
python scripts/audit_public.py
```

GitHub Pages publishes `/docs` from `codex/live-inference-demo`. The public root routes to the presentation demo. [Technical preview](docs/FRONTEND_PREVIEW.md) covers the separate Stlite page. [Private deployment runbook](docs/DEPLOYMENT.md) covers the older interactive backend and its release requirements. [Output-release policy](docs/OUTPUT_RELEASE.md) describes private artifact handling.
