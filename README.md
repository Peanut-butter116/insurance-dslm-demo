# Small Language Models for UK Motor Insurance Policy-Grounded Question Answering

This Tech Mahindra Makers Lab project studies whether a small language model can answer UK motor insurance questions from retrieved policy wording and refuse when the wording is insufficient. This repository gives Rama, Tushar and the next developer the demo, the original research entry points, and a route from the headline results back to the evidence.

## Try the demo

| Open | What you can inspect |
| --- | --- |
| [Live demo](https://peanut-butter116.github.io/insurance-dslm-demo/) | Ten illustrative scenarios with saved answers or refusals and display-approved wording. |
| [Test set of 76](https://peanut-butter116.github.io/insurance-dslm-demo/test-set.html) | Original saved D2000 Ministral-3B SFT + RAG responses at temperature 0.5, before the Qwen check. Search by wording, ID or outcome. The 63 answers and 13 refusals include errors. Benchmark answerability and model behaviour are shown separately. Citation text is visible in the saved response. The private browser supplies the original retrieved passages. |
| [User manual](https://peanut-butter116.github.io/insurance-dslm-demo/handover.html) | Demo walkthrough, deployment and private batch instructions. |

GitHub Pages replays saved material without signing in. Actual model inference runs in the authorised private GPU environment. See the [private batch commands](#run-a-larger-private-dataset) to ask new questions. The demo baseline uses temperature 0.5 with the Qwen check disabled.

## Reproduce an experiment

Run the commands below from `research/` unless a row says otherwise. A staging command builds job files locally. The [execution guide](research/REPRODUCE.md) gives input versions, Kaggle launch instructions, and the distinction between original workers, private inputs and unavailable source.

| Experiment | Python entry point and command | Inputs and compute | Output |
| --- | --- | --- | --- |
| D1000 export and original training | [Export](research/cloud/d1000/export.py), [stager](research/cloud/d1000/stage.py), [training worker](research/cloud/d1000/train_worker.py). `python -m cloud.d1000.stage --output "$RUN_DIR/d1000"` | Private D1000 inputs, frozen evaluation and migration manifests. GPU for training. | Validated export, adapter and historical predictions. |
| D1500 source validation and reviewed training | [Source audit](research/cloud/d1500_reproduction/audit.py), [tokenisation checks](research/cloud/d1500_reproduction/tokenisation.py), [release](research/cloud/d1500_reproduction/release.py), [GPU coordinator](research/cloud/d1500_reproduction/gpu_coordinator.py). In the private runtime run `python -c 'from cloud.d1500_reproduction.audit import main; main()'` for the read-only source audit. | Private D1500 source v1, historical D1000 archive and frozen split. The completed training job also needs the reviewed release, checkpoint store and GPU. | Source and tokenisation reconciliation, then the historical 1,221-train/83-validation adapter and predictions. |
| D2000 export, training and verification | [Export](research/cloud/d2000_training/prepare.py), [stager](research/cloud/d2000_training/stage.py), [trainer](research/cloud/d2000_training/train.py), [leakage check](research/cloud/d2000_training/leakage.py), [verification](research/cloud/d2000_training/verify.py). `python -m cloud.d2000_training.stage "$RUN_DIR/d2000-export"` | D1000 source v1, D2000 source v4, D1000 result archive v445. The completed recipe used a Kaggle T4. | Export manifest, adapter, checkpoint and reload receipts. |
| D1000 to D2000 source topics | [Source inventory](research/reports/d1000_d2000_distribution_audit/source_inventory.py), [closed-choice scorer](research/reports/d1000_d2000_distribution_audit/topic_closed_choice.py). In the offline CPU notebook: `python reports/d1000_d2000_distribution_audit/topic_closed_choice.py`. | D1000 v1 and D2000 v4, pinned Qwen weights and offline wheels. | Aggregate [topic distribution](research/reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv). |
| Policy retrieval and prompt assembly | [Index builder](research/src/ingest.py), [retrieval and prompts](research/src/rag.py). `python -m src.ingest` in the authorised research workspace. | Approved policy PDFs, Nomic embedding service and private Chroma directory. BGE reranking for a new batch. | Private chunks and retrieval index. The matched benchmark uses frozen passages. |
| Baseline and matched evaluation | [Historical D1000 evaluation](research/cloud/d1000/evaluation_only.py), [matched inference](research/cloud/d2000_evaluation/infer.py), [deterministic scorer](research/cloud/d2000_evaluation/score.py). `python -m cloud.d2000_evaluation.stage "$RUN_DIR/matched"` | Archived D1000/D2000 adapters, pinned base model, test manifest and original retrieval. GPU inference, CPU deterministic scoring. | Predictions, parse and citation-resolution checks, refusal counts and scoring receipts. |
| Paired D2000 temperature comparison | [Temperature worker](research/cloud/d2000_evaluation/temperature.py), [stager](research/cloud/d2000_evaluation/stage_temperature.py). `python -m cloud.d2000_evaluation.stage_temperature "$RUN_DIR/temperature"` | Saved 0.5 output and exact prompts and passages, selected D2000 adapter and private GPU. | 76 new 0.8 predictions and [paired refusal, parsing and citation counts](research/reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv). |
| Evidence support and blinded correctness | [Evidence grader](research/cloud/d2000_evaluation/evidence_grade.py), [blinded second review](research/cloud/d2000_evaluation/shared_correctness.py), [stager](research/cloud/d2000_evaluation/stage_shared_correctness.py). `python -m cloud.d2000_evaluation.stage_shared_correctness "$RUN_DIR/review" "$ORIGINAL_GRADE_RECEIPT" "$CATCHUP_RECEIPT"` | Both saved outputs, references, applicable wording, original grades and approved private GPU grader. | Private paired grades, nine-case human-review queue and [aggregate judgments](research/reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json). |
| Qwen post-generation check | [Decision worker](research/cloud/d2000_evaluation/qwen_postcheck.py), [stager](research/cloud/d2000_evaluation/stage_qwen_postcheck.py). `python -m cloud.d2000_evaluation.stage_qwen_postcheck "$RUN_DIR/qwen" "$TOPIC_NOTEBOOK_PY"` | Exact 0.5 candidates and passages, private anchors, pinned Qwen and offline CPU wheelhouse. | Private binary decisions, joined to the audit afterwards, and [aggregate outcomes](research/reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json). |
| Test browser, private batch and release | [Private browser](research/cloud/d2000_evaluation/test_set_browser.py), [batch CLI](scripts/handover_batch.py), [public audit](scripts/audit_public.py). `python -m cloud.d2000_evaluation.stage_test_set_browser "$RUN_DIR/browser"` or from root `python scripts/audit_public.py`. | Private browser needs the matched outputs and baseline receipt. Public checks and fixture need only the checkout. | Browser with private evidence mapping, batch receipts and public-asset scan. |

### Directory map

| Path | Contents |
| --- | --- |
| [`docs/`](docs/) | GitHub Pages files, including the illustrative examples, test set and manual. |
| [`scripts/`](scripts/) | Demo utilities, private batch entry point and public-asset audit. |
| [`backend/`](backend/) | Optional service and model integration. |
| [`research/cloud/`](research/cloud/) | Original hosted workers and Kaggle job builders, grouped by run. |
| [`research/experiments/`](research/experiments/), [`research/src/`](research/src/), [`research/eval/`](research/eval/) | Shared training, retrieval, generation and scoring code. |
| [`research/reports/`](research/reports/) | Public aggregate results, prompts and supporting audit scripts. |
| [`tests/`](tests/) | Public demo tests. |

### Clean-checkout walkthrough

Use Python 3.11 or later. From a new checkout, prepare and inspect two fictional records. The fixture exercises the actual prompt builder, refusal detector and citation resolver without model weights or network calls after dependency setup.

```sh
git clone https://github.com/Peanut-butter116/insurance-dslm-demo.git
cd insurance-dslm-demo
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
python scripts/audit_public.py

RUN_DIR="$(mktemp -d)"
cat > "$RUN_DIR/questions.jsonl" <<'JSONL'
{"id":"sample-01","question":"When does the fictional cover pay for glass repair?","persona":"end_user"}
{"id":"sample-02","question":"Does the fictional policy cover rental motorbikes?"}
JSONL
cat > "$RUN_DIR/contexts.jsonl" <<'JSONL'
{"qid":"sample-01","chunks":[{"id":"sample-glass","text":"Fictional cover pays for glass chip repair after an approved claim.","meta":{"insurer":"Example Mutual","doc_short":"Sample Motor","filename":"sample-motor.pdf","section_id":"G1","section_title":"Glass repair","page":1}}]}
{"qid":"sample-02","chunks":[]}
JSONL
cat > "$RUN_DIR/responses.jsonl" <<'JSONL'
{"qid":"sample-01","answer":"After an approved claim. [Example Mutual, Sample Motor, G1, p.1]","final_answer_present":true}
{"qid":"sample-02","answer":"This isn't addressed in the policy wording I have \u2014 please refer to a policy handler.","final_answer_present":true}
JSONL
python scripts/handover_batch.py --research-root research prepare \
  --questions "$RUN_DIR/questions.jsonl" --contexts "$RUN_DIR/contexts.jsonl" --output "$RUN_DIR/bundle"
python scripts/handover_batch.py --research-root research inspect \
  --bundle "$RUN_DIR/bundle" --responses "$RUN_DIR/responses.jsonl"
```

Expect `Prepared 2 private tasks`, then `responses: 2`, `refusals: 1`, `parsed: 2`, `citations: 1`, and `citations_resolved: 1`. Correctness and semantic support are unscored. Citation resolution means a citation identifies a supplied passage.

### Run a larger private dataset

Use the schemas above with one stable, unique question ID per row and the same ID as `qid` in the contexts file. Supply up to six ordered passages per question, using the illustrated metadata fields. For fresh retrieval use `--index "$PRIVATE_INDEX"` in place of `--contexts`, after building the Chroma index and starting the original embeddings and reranking dependencies. The [execution guide](research/REPRODUCE.md#new-private-batches) identifies those dependencies and where to obtain the matched runtime receipt, config and adapter. Set the variables below to paths in the private GPU environment, outside the Git checkout.

```sh
python scripts/handover_batch.py --research-root research prepare \
  --questions "$PRIVATE_DIR/questions.jsonl" --contexts "$PRIVATE_DIR/contexts.jsonl" --output "$PRIVATE_DIR/bundle"
python scripts/handover_batch.py --research-root research run \
  --bundle "$PRIVATE_DIR/bundle" --runtime-receipt "$D2000_INFERENCE_RECEIPT" \
  --adapter "$D2000_ADAPTER" --config "$D2000_CONFIG" --output "$PRIVATE_DIR/generated"
python scripts/handover_batch.py --research-root research inspect \
  --bundle "$PRIVATE_DIR/bundle" --responses "$PRIVATE_DIR/generated/predictions/d2000/responses.jsonl"
```

The worker verifies the adapter and effective decoding parameters. It saves predictions and runtime receipts privately. Keep benchmark inputs, model weights, original policy extracts, indices, references, grades and credentials in the authorised environment. Adding an illustrative example to the public site is a separate editorial change.

## Find the evidence

Kaggle links in this table require sign-in and explicit access to the named job. The public aggregate extracts omit row-level material.

| Finding | Public code and result | Private evidence |
| --- | --- | --- |
| Matched baseline covers 76 questions, 67 answerable and 9 unanswerable. Under the historical scoring rule at 0.5, 7/67 false refusals, 6/9 correct refusals, 70/76 parsed and 85/91 citations resolved. | [Scorer](research/cloud/d2000_evaluation/score.py) · [Paired metric CSV](research/reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv) | [Matched predictions and receipt](https://www.kaggle.com/code/scarletthe0116/d2000-matched-temperature-evaluation/output) |
| Under the historical scoring rule at 0.8, 2/67 false refusals, 5/9 correct refusals, 66/76 parsed and 93/94 citations resolved. This was a paired single-seed experiment. | [Temperature worker](research/cloud/d2000_evaluation/temperature.py) · [Paired metric CSV](research/reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv) | [Temperature comparison](https://www.kaggle.com/code/scarletthe0116/d2000-paired-temperature-sft-rag/output) |
| The [refusal scoring sensitivity note](research/reports/d2000_ministral3b_evaluation/refusal_scoring_sensitivity.md) explains why the 0.5 public replay contains one missed escalation and how to rescore both saved runs before revising the comparison. | [Read-only rescoring script](research/cloud/d2000_evaluation/rescore_temperature.py) | Full 0.8 predictions are private. |
| An automated review confirmed 39/67 fully correct at 0.5 and 42/67 at 0.8. Both had 37/67 fully correct and fully policy-supported. Each had 39/60 fully correct among questions answered at both settings. Eight shared pairs still had an unverifiable verdict. | [Blinded second review](research/cloud/d2000_evaluation/shared_correctness.py) · [Correctness aggregate](research/reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json) | [Paired evidence grades](https://www.kaggle.com/code/scarletthe0116/d2000-paired-temperature-evidence-regrade/output) · [Latest blinded review and nine-case queue](https://www.kaggle.com/code/scarletthe0116/d2000-shared-temperature-correctness/output) |
| On 63 candidates at 0.5, Qwen flagged 1/18 known incorrect or unsupported answers, preserved 37/37 confirmed correct and supported answers, and passed all 14 confirmed incorrect answers. These comparisons use the automated audit grades. | [Post-check scorer](research/cloud/d2000_evaluation/qwen_postcheck.py) · [Frozen rule](research/reports/d2000_ministral3b_evaluation/QWEN_POSTCHECK_PROMPT.md) · [Qwen aggregate](research/reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json) | [Decision-model output and policy examples](https://www.kaggle.com/code/scarletthe0116/d2000-qwen-postcheck/output) |
| Closed-choice topic scoring covered all 1,988 unique source records. These are LLM-assigned topics with semantic accuracy unmeasured. | [Topic scorer](research/reports/d1000_d2000_distribution_audit/topic_closed_choice.py) · [Aggregate topic CSV](research/reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv) | [Source audit notebook](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit/output) |

The inherited parse rule counts a recognised refusal or at least one parseable citation. Correctness assesses the policy answer. Support assesses whether the supplied passages justify its material claims. Refusal behaviour is measured against benchmark answerability. Keep these denominators and the unresolved grades visible when citing results.

See the [source and execution notes](research/REPRODUCE.md) for the exact historical stages and known gaps.
