"""Render the closed-choice aggregate receipt as CSV, chart and Markdown."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from pathlib import Path

from topic_closed_choice import FAIL, GROUPS, HERE, PROMPT_FILE, PROMPT_VERSION, choices, sha, verify_chunk

HEADERS = ("Category", "D1000 n", "D1000 %", "Hastings Direct additions n",
           "Hastings Direct additions %", "D2000 overall n", "D2000 overall %",
           "Additions minus D1000 (percentage points)", "D2000 overall minus D1000 (percentage points)")
DENOMS = (1000, 988, 1988)
DISPLAY = {
    "own_vehicle_damage_repair": "Own vehicle damage and repair",
    "fire_theft_security": "Fire, theft and security",
    "glass_windscreen": "Glass and windscreen",
    "third_party_liability_legal": "Third-party liability and legal",
    "courtesy_replacement_vehicle": "Courtesy or replacement vehicle",
    "breakdown_recovery": "Breakdown and recovery",
    "personal_injury_belongings": "Personal injury and belongings",
    "drivers_vehicles_permitted_use": "Drivers, vehicles and permitted use",
    "driving_abroad": "Driving abroad",
    "claims_policy_administration": "Claims and policy administration",
    "other_unclear": "Other or unclear",
    FAIL: "Classification failed",
}


def summarize(receipt):
    mapping = choices(PROMPT_FILE.read_text())
    assert receipt["status"] == "complete" and receipt["scope"] == "closed_choice_source_topics"
    assert receipt["prompt_version"] == PROMPT_VERSION and receipt["prompt_sha256"] == sha(PROMPT_FILE)
    assert receipt["code_to_topic"] == mapping
    proof = receipt["candidate_verification"]
    assert proof["distinct"] and proof["token_count_per_code"] == 1
    assert set(proof["token_ids"]) == set(mapping) and len(set(proof["token_ids"].values())) == 11
    assert receipt["hastings_direct_additions"] == DENOMS[1]
    chunk_size = receipt["chunk_size"]
    assert set(receipt["chunks"]) == {str(i) for i in range((DENOMS[2]+chunk_size-1)//chunk_size)}
    expected = dict(zip(GROUPS, DENOMS[:2]))
    assert receipt["expected"] == expected
    labels = (*mapping.values(), FAIL)
    total_counts = {group: Counter() for group in GROUPS}
    reasons = {"input_failures": Counter(), "inference_failures": Counter()}
    for number, chunk in receipt["chunks"].items():
        assert set(chunk["counts"]) == set(GROUPS)
        group_sizes = {group: sum(chunk["counts"][group].values()) for group in GROUPS}
        assert sum(group_sizes.values()) == min(chunk_size, DENOMS[2]-chunk_size*int(number))
        verify_chunk(chunk, group_sizes, labels)
        for group in GROUPS:
            total_counts[group].update(chunk["counts"][group])
        for reason, counts in reasons.items():
            data = chunk[reason]
            assert set(data) == set(GROUPS) and all(type(n) is int and n >= 0 for n in data.values())
            counts.update(data)
    assert {group: sum(counts.values()) for group, counts in total_counts.items()} == expected
    total_failures = sum(total_counts[group][FAIL] for group in GROUPS)
    assert proof["assistant_boundary_rows_verified"] == DENOMS[2] - sum(reasons["input_failures"].values())
    assert total_failures == sum(sum(counts.values()) for counts in reasons.values())
    rows = []
    for label in labels:
        a, b = (total_counts[group][label] for group in GROUPS)
        combined = a + b
        p, q, r = (Fraction(100*n, d) for n, d in zip((a, b, combined), DENOMS))
        rows.append((label, a, p, b, q, combined, r, q-p, r-p))
    assert all(row[1] + row[3] == row[5] for row in rows) and sum(row[5] for row in rows) == DENOMS[2]
    assert sum(row[7] for row in rows) == sum(row[8] for row in rows) == 0
    return rows, reasons


def format_row(row, markdown=False):
    result = [f"{float(value):.2f}" if isinstance(value, Fraction) else str(value) for value in row]
    if markdown:
        for index in (2, 4, 6):
            result[index] += "%"
        for index in (7, 8):
            result[index] = f"{float(row[index]):+.2f}"
    return result


def draw_chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ordered = sorted(rows, key=lambda row: (row[0] in {"other_unclear", FAIL}, -row[5], row[0]))
    names = [DISPLAY[row[0]] for row in ordered]
    a, b = ([float(row[index]) for row in ordered] for index in (2, 4))
    peak = max(a + b)
    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    fig.subplots_adjust(left=.37, right=.94, bottom=.11, top=.81)
    fig.text(.37, .94, "Motor insurance question topics", fontsize=17, fontweight="bold")
    fig.text(.37, .895, "LLM-assigned topic estimates by source cohort", fontsize=10, color="#425368")
    y = range(len(ordered))
    colors = ("#203f6b", "#147c76")
    ax.barh([i-.18 for i in y], a, height=.33, color=colors[0], label="D1000 (1,000)")
    ax.barh([i+.18 for i in y], b, height=.33, color=colors[1], label="Hastings Direct additions (988)")
    ax.set_yticks(list(y), names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, peak*1.19)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Share of source records")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3ec", linewidth=.6)
    ax.tick_params(axis="both", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=2, frameon=False, borderaxespad=0)
    for i, pair in enumerate(zip(a, b)):
        for offset, value, color in zip((-.18, .18), pair, colors):
            ax.text(value+peak*.014, i+offset, f"{value:.1f}%", va="center", color=color, fontsize=8)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def describe(row, offset):
    n = DENOMS[(offset - 1)//2]
    return f"{row[offset]:,}/{n:,} ({float(row[offset+1]):.2f}%)"


def write_report(rows, reasons, receipt, path):
    failed = next(row for row in rows if row[0] == FAIL)
    coverage = [(total - failed[index], total) for index, total in zip((1, 3, 5), DENOMS)]
    valid_shares = [f"{n:,}/{d:,} ({n/d:.2%})" for n, d in coverage]
    named = [row for row in rows if row[0] not in {"other_unclear", FAIL} and row[5]]
    top = sorted(named, key=lambda row: (-row[5], row[0]))[:3]
    shifts = [row for row in rows if row[0] != FAIL]
    up = sorted((row for row in shifts if row[7]>0), key=lambda row: (-row[7], row[0]))[:3]
    down = sorted((row for row in shifts if row[7]<0), key=lambda row: (row[7], row[0]))[:3]
    previous = receipt["previous_generation_review"]
    contextual_counts = previous["contextual_label_token_counts"]
    usable_lengths = {label: [size for size in variants.values() if size is not None]
                      for label, variants in contextual_counts.items()}
    assert set(usable_lengths) == set(choices(PROMPT_FILE.read_text()).values())
    assert all(usable_lengths.values())
    longest = max(map(max, usable_lengths.values()))
    cap_check = ("Both caps could accommodate every allowed label." if longest <= 16
                 else "At least one checked label form exceeded the initial cap.")
    proof = receipt["candidate_verification"]
    prefix = "a leading space" if proof["continuation_prefix"] == " " else "no leading space"
    table = ["| " + " | ".join(HEADERS) + " |", "| --- |" + " ---: |"*(len(HEADERS)-1)]
    table.extend("| " + " | ".join(format_row(row, markdown=True)) + " |" for row in rows)

    def shift(row):
        return (f"- **{DISPLAY[row[0]]}** had {describe(row, 1)} in D1000, {describe(row, 3)} "
                f"in the additions and {describe(row, 5)} overall. The shifts were "
                f"{float(row[7]):+.2f} points for additions and {float(row[8]):+.2f} points overall.")

    sections = [
        "# D1000–D2000 question topics",
        (f"**Classification coverage:** D1000 {valid_shares[0]}, Hastings Direct additions "
         f"{valid_shares[1]}, and D2000 overall {valid_shares[2]}. These are **LLM-assigned topic estimates**. "
         f"Technical failures totalled {failed[5]:,}, with {sum(reasons['input_failures'].values()):,} input "
         f"failures and {sum(reasons['inference_failures'].values()):,} inference failures."),
        ("The private rerun scored all 1,988 records in source v1 and v4, including the 255 that had a valid "
         "label in the prior run. The 1,000 unchanged records contribute one judgment each to both summaries. "
         "For every row, D1000 plus the additions equals D2000 overall."),
        "\n".join(table),
        "## Largest topic differences",
        ("The most common named topics overall were " +
         ", ".join(f"{DISPLAY[row[0]].lower()} at {describe(row, 5)}" for row in top) + ".")
        if top else "No records received a named topic.",
        "**Increases**\n\n" + ("\n".join(map(shift, up)) or "No topic share increased."),
        "**Decreases**\n\n" + ("\n".join(map(shift, down)) or "No topic share decreased."),
        "## Scoring and interpretation",
        (f"Model `{receipt['model']}` used prompt `{PROMPT_VERSION}` and {receipt['scoring']['dtype']} "
         "inference. The pinned tokenizer verified each A–K candidate as a distinct single token "
         f"at the assistant answer position with {prefix}. The same assistant boundary was verified "
         f"on {proof['assistant_boundary_rows_verified']:,} prompts. The scorer selected the highest "
         "next-token logit among those candidates. The prompt contained the question and fixed topic "
         "codebook and excluded source metadata. [Code-to-topic mapping and prompt](TOPIC_PROMPT_CLOSED_CHOICE.md)"),
        (f"The prior run allowed 16 new tokens initially and 32 on retry. The longest checked label continuation "
         f"used {longest} tokens. {cap_check} Its parser received only generated tokens. The greedy retry changed the cap "
         "but retained the same early rejection of text that did not match any label prefix, so it could not "
         "recover a response already rejected for that reason. The prior aggregate receipts did not retain "
         "rejected strings or their stop reasons. The cause of its 1,733 failures remains unknown. "
         "[Previous aggregate report](TOPIC_DISTRIBUTION_REPORT.md)"),
        ("Semantic accuracy remains unmeasured because the audit has no independent reference labels. "
         "In the earlier fictional test, the same model assigned a courtesy-car question to theft. "
         "That case illustrates the risk of assigning an incident label when the customer asks about a benefit. "
         "[Earlier smoke receipt](offline_classifier_smoke_receipt.json)"),
        "[Aggregate CSV](topic_distribution_closed_choice.csv) · [Grouped chart](topic_distribution_closed_choice.png) · "
        "[Aggregate run receipt](topic_closed_choice_receipt.json)",
    ]
    path.write_text("\n\n".join(sections) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    rows, reasons = summarize(receipt)
    with (args.output/"topic_distribution_closed_choice.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        writer.writerows(format_row(row) for row in rows)
    draw_chart(rows, args.output/"topic_distribution_closed_choice.png")
    write_report(rows, reasons, receipt, args.output/"TOPIC_DISTRIBUTION_CLOSED_CHOICE_REPORT.md")


if __name__ == "__main__":
    main()
