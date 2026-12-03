"""Render aggregate correctness and an optional private example appendix."""
import argparse
import json
from pathlib import Path


def tally(receipt, examples=()):
    shared = receipt["shared_correctness"]
    overall = receipt["all_correctness"]
    added = receipt["added_correctness"]
    shared_supported = receipt["shared_correct_and_supported"]
    overall_supported = receipt["all_correct_and_supported"]
    lines = [
        "# D2000 SFT + RAG temperature correctness review", "",
        "## The 60 answerable questions answered at both temperatures", "",
        "| Outcome | Questions | Share of 60 |", "| --- | ---: | ---: |",
    ]
    outcomes = {"both": "Fully correct at both", "only_05": "Fully correct only at 0.5",
                "only_08": "Fully correct only at 0.8", "neither": "Fully correct at neither",
                "unresolved": "Unresolved at either temperature"}
    for key, label in outcomes.items():
        n = shared["pairs"][key]
        lines.append(f"| {label} | {n} | {n/60:.1%} |")

    def confirmed(row, arm):
        return f"{row['confirmed'][arm]}/{row['n']} ({row['confirmed'][arm]/row['n']:.1%})"

    def metric(label, row):
        low, high = row["net_range"]
        return (f"| {label} | {confirmed(row, 't05')} | {confirmed(row, 't08')} | "
                f"{row['net']:+d} | {low:+d} to {high:+d} |")

    lines += ["",
        f"Confirmed full correctness was {confirmed(shared, 't05')} at 0.5 and {confirmed(shared, 't08')} at 0.8. "
        f"The net change was {shared['net']:+d} answers. Resolving unverified grades could put the net change between "
        f"{shared['net_range'][0]:+d} and {shared['net_range'][1]:+d}.",
        "",
        "## All 67 answerable questions", "",
        "| Metric | 0.5 | 0.8 | Net answers | Possible net answers |",
        "| --- | ---: | ---: | ---: | ---: |",
        metric("Fully correct across all answerable questions", overall),
        metric("Fully correct on the five 0.8-only attempts", added),
        metric("Fully correct and fully supported across all answerable questions", overall_supported),
        metric("Fully correct and fully supported on the 60 shared questions", shared_supported),
        "", "Refusals receive no full correctness credit. The possible ranges assign the unresolved judgments every allowable "
        "outcome while holding the remaining grades fixed. The separate support metric uses the passages supplied to generation.",
        "",
        f"Unresolved correctness grades at 0.5 and 0.8 were {shared['unresolved']['t05']} and {shared['unresolved']['t08']} "
        f"among shared answers, and {overall['unresolved']['t05']} and {overall['unresolved']['t08']} over all answerable questions.",
        "",
        "## Review method", "",
        f"The original ledger had ten missing grades across {receipt['distinct_technical_affected']} distinct questions. "
        f"A second automated review by {receipt['judge']} at revision {receipt['judge_revision']} assessed "
        f"{receipt['selected_responses']} responses in {receipt['selected_questions']} pairs. "
        "The review used both sides of each pair, hid temperature and prior grades and rationale, and saved verdicts before unblinding. "
        "It reused the same judge weights with separate passes for correctness, retrieval support and the decisive clause. "
        "The original grades still apply outside the selected set. A judge verdict involving a missing grade, ambiguity or conflict "
        "can remain unfixed. This is a single-seed benchmark with no independent human adjudication.",
        "",
        f"The ledger records both old and new verdicts. {receipt['changed_assessments']} substantive assessments changed in correctness "
        f"or support. The private Sijia queue contains {receipt['manual_queue_questions']} prioritised cases.",
        "",
    ]
    if examples:
        lines += ["## Private examples", ""]
        for i, example in enumerate(examples, 1):
            lines += [f"### Example {i}", "", example["question"], ""]
            for arm, verdict, answer in zip(("0.5", "0.8"), example["review"], (example["answer_05"], example["answer_08"])):
                lines += [f"**{arm} — {verdict['correctness'].replace('_', ' ')}.** {verdict['rationale']}", "",
                          f"Policy wording ({verdict['reference_id']})", "", f"> {verdict['clause']}", "",
                          f"Saved answer at {arm}", "", *["    " + line for line in answer.splitlines()], ""]
    elif receipt["examples"]:
        lines += ["The factual examples with saved answers and exact clauses are in the private catch-up report.", ""]
    if shared["net_range"][0] <= 0 <= shared["net_range"][1]:
        shared_conclusion = "The test does not establish a correctness advantage on questions both temperatures answered."
    else:
        shared_winner = "0.8" if shared["net"] > 0 else "0.5"
        shared_conclusion = f"Temperature {shared_winner} produced more fully correct shared answers in this review."
    additional = added["confirmed"]["t08"]
    overall_conclusion = (
        f"Across all 67 answerable questions, 0.8 produced {abs(overall['net'])} "
        f"{'more' if overall['net'] > 0 else 'fewer'} confirmed correct answers. "
        if overall["net"] else "Across all 67 answerable questions, both temperatures had the same confirmed correctness count. "
    )
    lines += ["## For Rama and Tushar", "",
              shared_conclusion + " " + overall_conclusion +
              f"{additional} confirmed correct answers at 0.8 came from its five extra attempts. "
              "The demo choice should also account for support and refusal behaviour. "
              "This single-seed review provides limited evidence for changing the demo temperature.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-examples", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    examples = json.loads(args.private_examples.read_text()) if args.private_examples else []
    args.output.write_text(tally(receipt, examples), encoding="utf-8")


if __name__ == "__main__":
    main()
