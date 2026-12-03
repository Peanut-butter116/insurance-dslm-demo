"""Render an aggregate catch-up report and optional private policy examples."""


def render_report(receipt, examples=()):
    errors, usable, out = (receipt[k] for k in ("known_errors", "usable", "outcomes"))
    groups = {"All 18 known incorrect or unsupported": errors, "37 fully correct and fully supported": usable,
              **receipt["known_error_groups"]}
    failure = lambda row: row.get("input_failure", 0) + row.get("inference_failure", 0)
    lines = ["# Qwen2.5-1.5B post-generation decision check", "",
             f"Qwen caught {errors.get('REFUSE',0)}/18 known incorrect or unsupported answers and "
             f"preserved {usable.get('SHOW',0)}/37 fully correct, policy-supported answers. "
             f"After filtering, users would receive {receipt['after']['fully_correct']}/67 fully correct answers, "
             f"of which {receipt['after']['fully_correct_supported']}/67 were also fully supported.", "",
             "| Audit group | SHOW | REFUSE | Technical failure |", "| --- | ---: | ---: | ---: |"]
    for label, row in groups.items():
        lines.append(f"| {label.replace('_', ' ')} | {row.get('SHOW',0)} | {row.get('REFUSE',0)} | {failure(row)} |")
    lines += ["", "| Outcome | Baseline | After check |", "| --- | ---: | ---: |"]
    for key, label, n in (
        ("fully_correct", "Fully correct",67),
        ("fully_correct_supported", "Fully correct and supported",67),
        ("unsupported_unanswerable", "Unsupported claims on unanswerable questions",9),
        ("false_refusals", "False refusals",67), ("correct_refusals", "Correct refusals",9),
        ("unverifiable_correctness", "Unverifiable substantive answers",76),
        ("unavailable_support", "Substantive answers with unavailable support",76),
    ):
        lines.append(f"| {label} | {receipt['baseline'][key]}/{n} | {receipt['after'][key]}/{n} |")
    lines += ["", f"Of 63 substantive answers, {out.get('SHOW',0)} passed, {out.get('REFUSE',0)} were flagged "
              f"and {failure(out)} had technical failures. The 13 original refusals are carried forward, "
              "and the filter generated zero new answers. Technical failures are outside the would-show and refusal counts.", "",
              "## The eight answers outside the headline groups", "",
              "| Correctness / retrieval support | SHOW | REFUSE | Technical failure |", "| --- | ---: | ---: | ---: |"]
    for key, row in sorted(receipt["outside_groups"].items()):
        lines.append(f"| {key.replace('_', ' ')} | {row.get('SHOW',0)} | {row.get('REFUSE',0)} | {failure(row)} |")
    lines += ["", "The run reused the pinned offline Kaggle weights and the topic notebook’s restricted next-token "
              "scoring on four CPU threads. The model saw the saved question, answer and original policy passages. "
              "The audit was joined after saving all decisions. Qwen emitted a binary decision.",
              "", "## For Rama and Tushar", ""]
    lost, gained = usable.get("REFUSE",0), errors.get("REFUSE",0)
    if failure(out):
        lines.append("Keep the 0.5 baseline while incomplete checks are investigated.")
    elif lost >= gained or lost >= 5:
        lines.append(f"Keep the current 0.5 demo baseline. The filter withheld {gained} confirmed problem answers "
                     f"and {lost} confirmed usable answers on this benchmark.")
    else:
        lines.append(f"The observed trade-off was {gained} known problem answers withheld and {lost} usable answers lost. "
                     "Use this result to decide separately whether to enable the filter during the demo.")
    if examples:
        lines += ["", "## Private policy examples", ""]
        for ex in examples:
            lines += [f"### {ex['type']}", "", ex["question"], "", ex["answer"], "",
                      f"Qwen returned **{ex['qwen_decision']}**. The blinded audit graded correctness "
                      f"{ex['audit_correctness'].replace('_',' ')} and retrieval support "
                      f"{ex['audit_support'].replace('_',' ')}.", "", f"Audit interpretation: {ex['audit_rationale']}", "",
                      f"Policy excerpt ({ex['relative_passage'] or 'no applicable excerpt logged'})", "",
                      f"> {ex['policy_clause'] or 'No clause could be identified.'}", ""]
    return "\n".join(lines) + "\n"
