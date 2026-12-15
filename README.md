# UK motor insurance Q&A demo website

> **Student research project**
> Sijia He developed this prototype during her internship at Tech Mahindra Makers Lab in London. It is for education and research only. Commercial or industrial use is not permitted. The saved responses are experimental and should not be used to make insurance or claims decisions.

**[Main research repository](https://github.com/Peanut-butter116/uk-motor-insurance-dslm)** | [Final documents](https://github.com/Peanut-butter116/uk-motor-insurance-dslm/tree/main/deliverables) | [Data catalogue](https://github.com/Peanut-butter116/uk-motor-insurance-dslm/blob/main/data/README.md) | [Reproduce the research](https://github.com/Peanut-butter116/uk-motor-insurance-dslm/blob/main/REPRODUCE.md)

This repository hosts the public website for the Tech Mahindra Makers Lab project. Use the main research repository for training, evaluation, private batches and the final internship handover.

## Try the demo

| Open | What you can inspect |
| --- | --- |
| [Live demo](https://peanut-butter116.github.io/insurance-dslm-demo/) | Ten illustrative scenarios with saved answers or refusals and display-approved wording. |
| [Test set of 76](https://peanut-butter116.github.io/insurance-dslm-demo/test-set.html) | Original saved D2000 Ministral-3B SFT + RAG responses at temperature 0.5, before the Qwen check. Search by wording, ID or outcome. The 63 answers and 13 refusals include errors. Benchmark answerability and model behaviour are shown separately. Citation text is visible in the saved response. The private browser supplies the original retrieved passages. |
| [User manual](https://peanut-butter116.github.io/insurance-dslm-demo/handover.html) | Demo walkthrough, deployment and private batch instructions. |

GitHub Pages replays saved material without signing in. Actual model inference runs in the authorised private GPU environment. See the [private batch commands](https://github.com/Peanut-butter116/uk-motor-insurance-dslm#run-a-larger-private-dataset) to ask new questions. The demo baseline uses temperature 0.5 with the Qwen check disabled.

## Website files

| Path | Role |
| --- | --- |
| [docs/index.html](docs/index.html) | Entry point for GitHub Pages |
| [Page](docs/presentation-demo.html), [JavaScript](docs/presentation-demo.js) and [examples](docs/public-examples.json) | Ten saved scenarios and citation navigation |
| [Test viewer](docs/test-set.html) and [manual](docs/handover.html) | Saved responses, setup and interpretation |
| [Technical preview](docs/research-preview.html) and [preview builder](scripts/build_preview.py) | Earlier browser preview |
| [Website audit](scripts/audit_public.py) and [tests](tests/) | Release checks and regression tests |

The optional [Streamlit](app.py) and [Gradio](gradio_app.py) interfaces, [client](client/), [backend](backend/), [configuration](config/), [notebooks](notebooks/) and [deployment tools](deploy/) support earlier demo environments. GitHub Pages runs independently of them. See the [deployment notes](docs/DEPLOYMENT.md) before using those optional components.

## Preview locally

From the repository root, run the following commands and open [the local site](http://127.0.0.1:8765/). Select “Courtesy car during repair”, follow citation [1], then try “Motorbike hire abroad” to inspect a refusal.

```sh
python3 scripts/audit_public.py
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

For the complete web suite, install `requirements-test.txt` in a clean Python virtual environment and run `python -m pytest -q`. Publish the `docs/` directory from `main`. Do not put private inputs, policy extracts, model weights or credentials into the website.

## Older links

The former research files and final documents are preserved in the [pre-migration snapshot](https://github.com/Peanut-butter116/insurance-dslm-demo/tree/316c3e65f25c8b2535bc77dddf82d8b6fd3be473). For current paths, remove the former `research/` prefix and use the [main repository](https://github.com/Peanut-butter116/uk-motor-insurance-dslm).
