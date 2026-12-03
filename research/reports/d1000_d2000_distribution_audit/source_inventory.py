"""Aggregate deterministic source audit for use in an approved private runtime."""
import argparse
from collections import Counter
from pathlib import Path

from audit import RUNS, SOURCE_PINS, cohorts, compare, content_hash, digest, dump, load_source, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/source_inventory.json"))
    parser.add_argument("--private-rows", action="store_true", help="Save the private row-level lineage ledger")
    args = parser.parse_args()
    if args.private_rows and not args.output.resolve().is_relative_to("/kaggle/working"):
        parser.error("The private row ledger requires the approved hosted output directory.")
    sources = []
    for run, basename in zip(RUNS, ("uk_motor_qa_d1000_manifest.json", "uk_motor_qa_d1988_manifest.json")):
        paths = [path for path in args.mount.rglob(basename) if sha(path) == SOURCE_PINS[run][0]]
        if len(paths) != 1:
            raise ValueError(f"Expected one pinned source export for {run}, got {len(paths)}.")
        sources.append(load_source(run, paths[0]))
    groups = cohorts(*sources)
    if args.private_rows:
        path = args.output.with_name("source_rows.jsonl")
        with path.open("x", encoding="utf-8") as stream:
            path.chmod(0o600)
            for run, population, group in zip(RUNS, sources, groups):
                for eid, row in population.items():
                    stream.write(dump({"run": run, "example_id": eid, "cohort": group[eid],
                                       "record_sha256": digest(row), "source_content_sha256": content_hash(row),
                                       "recorded_answerability": row.get("answerability"),
                                       "scenario_status": "pending_endpoint",
                                       "evidence_status": "pending_endpoint",
                                       "target_status": "not_applicable"}) + "\n")
    populations = [list(source.values()) for source in sources]
    additions = [row for eid, row in sources[1].items() if groups[1][eid] == "D2000_only"]
    fields = ("answerability", "generation_model", "data_origin", "insurer", "policy_id", "policy_version")
    for row in populations[0] + populations[1]:
        for field in fields:
            if row.get(field) in (None, ""):
                row[field] = "missing"
    result = {
        "source_rows": dict(zip(RUNS, map(len, populations))),
        "source_cohorts": {run: dict(Counter(group.values())) for run, group in zip(RUNS, groups)},
        "unique_content": {run: len({content_hash(row) for row in population})
                           for run, population in zip(RUNS, populations)},
        "D2000_only": len(additions),
        "comparison": {field: compare(*populations, field) for field in fields},
        "D2000_only_distributions": {field: compare([], additions, field) for field in fields},
        "source_manifest_sha256": {run: SOURCE_PINS[run][0] for run in RUNS},
        "classifier_calls": 0,
    }
    write_json(args.output, result)
    print("Pinned manifests, source JSONL hashes and ID counts reconciled.")


if __name__ == "__main__":
    main()
