# Refusal scoring sensitivity: typographic apostrophes

The archived [paired CSV](paired_temperature_comparison.csv) uses the original exact-phrase refusal detector. In [PQ-0159](https://peanut-butter116.github.io/insurance-dslm-demo/test-set.html#PQ-0159), the saved 0.5 response escalates to a policy handler but was labelled Answered because its apostrophe is typographic. Normalising curly apostrophes **only for refusal detection** changes just that case in the 76 public 0.5 responses. The public replay still shows the archived labels.

| 0.5 metric | Historical | Apostrophe sensitivity |
| --- | ---: | ---: |
| Correct refusals | 6/9 | 7/9 |
| False refusals | 7/67 | 7/67 |
| Parsed under the temperature scorer’s rule | 70/76 | 71/76 |

The 0.8 outputs have not been rescored here. Do not combine this 0.5 sensitivity result with the historical 0.8 count to report a revised temperature effect. The correctness and evidence-support judgments are separate; this check does not revise them. The Qwen postcheck remains a historical evaluation of its original inputs.

## Recompute the paired comparison from saved outputs

In an authorised environment, download the original output bundles, not a new run. Keep the baseline receipt adjacent to its original `matched_eval/` directory, and keep the paired receipt next to `temperature_private_predictions.jsonl`. From the repository’s `research/` directory:

```bash
python -m cloud.d2000_evaluation.rescore_temperature \
  /private/baseline/d2000_matched_inference_receipt.json \
  /private/paired/temperature_run_receipt.json > /private/temperature_apostrophe_sensitivity.json
```

The script verifies the frozen inputs and historical counts before applying the same apostrophe mapping to both runs. It reports the historical and normalised results, changed question IDs, and paired transitions. It does not run inference or modify either prediction file. Inspect changed IDs against the original responses before replacing any report, deck, or demo numbers; keep private predictions and evidence out of the public repository.
