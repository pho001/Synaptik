"""Index stored parity reports without overlaying runs from different corpora or revisions."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re

from catalog import BACKENDS, COMMIT, STAGES, VERSION, dump, read_results, sha256

SCHEMA_FILE = "onnx-parity.tsv"
TYPE_FILE = "onnx-types.tsv"
DIGEST = re.compile(r"[0-9a-f]{64}").fullmatch


def metadata(path):
    # catalog.dump writes sorted, indented keys. Read only the metadata, not repeated
    # fixture/branch bodies (the workspace archive can contain many GB of JSON).
    def field(data, key, *, tail=False):
        marker = f'\n  "{key}": '.encode()
        index = (data.rfind if tail else data.find)(marker)
        if index < 0:
            raise ValueError(f"missing report field {key}")
        start = index + len(marker)
        return json.JSONDecoder().raw_decode(data[start:start + 64 * 1024].decode("ascii"))[0]

    with path.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
        source = field(data, "source", tail=True)
        errors = field(data, "corpus_errors")
        corpus = field(data, "corpus_sha256")
    if (source.get("version"), source.get("commit")) != (VERSION, COMMIT) or errors or not DIGEST(corpus or ""):
        raise ValueError("report is not from an intact corpus on the pinned ONNX version and commit")
    return corpus


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def write_tsv(path, headings, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(headings)
        writer.writerows(data)


def raw_passes(path, corpus, archived):
    result = {}
    for row in read_results(path):
        if (row.get("_parse_error") or row.get("stage") != "passed" or row.get("corpus_sha256") != corpus
                or not DIGEST(row.get("model_sha256") or "") or not all(row.get(s) == "passed" for s in STAGES)):
            continue
        if not archived and (row.get("export_profile") != "standard" or not row.get("oracle")):
            raise ValueError(f"passing baseline/focused result lacks standard profile or oracle in {path}")
        name = row["fixture"]
        if name in result:
            raise ValueError(f"duplicate passing fixture {name} in {path}")
        result[name] = row
    return result


def collect(directory, tier, schema_keys, type_keys):
    corpus = metadata(directory / "onnx-parity.json")
    raw_files = {backend: directory / f"onnx-conformance-{backend}.tsv" for backend in BACKENDS}
    passed = {backend: raw_passes(path, corpus, tier == "archive") for backend, path in raw_files.items()}
    schema_file, type_file = directory / SCHEMA_FILE, directory / TYPE_FILE
    schemas, types = {}, {}
    for row in rows(schema_file):
        key = (row["schema"], row["backend"])
        if key not in schema_keys or row["status"] == "missing-test":
            continue
        if key in schemas or row["status"] not in ("passing", "failing", "unsupported"):
            raise ValueError(f"invalid or duplicate schema result {key}")
        if row["status"] == "passing" and (not int(row["tested_fixtures"]) or not passed[key[1]]):
            raise ValueError(f"passing schema without a validated backend result: {key}")
        schemas[key] = row["status"]
    if type_file.is_file():
        for row in rows(type_file):
            if row["status"] != "passing":
                continue
            key = (row["schema"], row["backend"], row["port"], row["type"])
            if key not in type_keys:
                continue
            fixtures = sorted(set(json.loads(row["fixtures"])) & passed[key[1]].keys())
            if not fixtures or key in types:
                raise ValueError(f"type observation without validated fixture or with duplicate row: {key}")
            types[key] = fixtures[0]
    files = [schema_file, *raw_files.values(), *([type_file] if type_file.is_file() else [])]
    return {"tier": tier, "corpus_sha256": corpus, "table_sha256": {p.name: sha256(p) for p in files},
            "passing_raw_cases": {side: len(cases) for side, cases in passed.items()},
            "schema_statuses": dict(Counter(schemas.values())), "type_observations": len(types)}, schemas, types


def consolidate(root, baseline, focused, output):
    baseline = baseline.resolve()
    root = root.resolve()
    focused = {path.resolve() for path in focused}
    if baseline in focused:
        raise ValueError("baseline cannot also be focused evidence")
    schema_keys = {(r["schema"], r["backend"]) for r in rows(baseline / SCHEMA_FILE)}
    type_keys = {(r["schema"], r["backend"], r["port"], r["type"]) for r in rows(baseline / TYPE_FILE)}
    archives = {p.parent for p in root.rglob(SCHEMA_FILE)} - {baseline} - focused
    sources, excluded = {}, {}
    schemas, types = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for tier, directories in (("baseline", [baseline]), ("focused", sorted(focused)), ("archive", sorted(archives))):
        for directory in directories:
            name = directory.relative_to(root).as_posix() if directory.is_relative_to(root) else str(directory)
            try:
                source, observed, typed = collect(directory, tier, schema_keys, type_keys)
            except (OSError, ValueError, KeyError) as error:
                if tier != "archive":
                    raise
                excluded[name] = str(error)
                continue
            sources[name] = source
            for key, status in observed.items():
                schemas[key][name] = status
            for key, fixture in typed.items():
                types[key][tier].append((name, fixture))

    schema_counts, type_counts = defaultdict(Counter), defaultdict(Counter)
    observed_by_backend = defaultdict(set)
    schema_rows, type_rows = [], []
    for schema, backend in sorted(schema_keys):
        statuses = schemas[schema, backend]
        passes = {tier: [name for name, result in statuses.items() if result == "passing" and sources[name]["tier"] == tier]
                  for tier in ("baseline", "focused", "archive")}
        grade = next((tier for tier, values in passes.items() if values), "missing-test")
        schema_counts[backend][grade] += 1
        if grade != "missing-test":
            observed_by_backend[backend].add(schema)
        # Failures are retained as observations of their own run, not carried
        # forward as current failures or hidden by a pass from another corpus.
        failures = {name: result for name, result in statuses.items() if result != "passing"}
        schema_rows.append((schema, backend, grade, *(json.dumps(names) for names in passes.values()), json.dumps(failures)))
    for schema, backend, port, dtype in sorted(type_keys):
        observations = types[schema, backend, port, dtype]
        grade = next((tier for tier in ("baseline", "focused", "archive") if observations.get(tier)), "missing-test")
        type_counts[backend][grade] += 1
        type_rows.append((schema, backend, port, dtype, grade, json.dumps(observations)))
    common = set.intersection(*(observed_by_backend[backend] for backend in BACKENDS))
    summary = {"source": {"version": VERSION, "commit": COMMIT}, "schema_cells": dict(schema_counts),
               "type_cells": dict(type_counts), "schemas_observed_on_both": len(common),
               "operator_names_observed_on_both": len({s.rsplit("@", 1)[0] for s in common}),
               "sources": dict(Counter(source["tier"] for source in sources.values())), "excluded_archives": len(excluded)}
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "schemas.tsv", ("schema", "backend", "best_evidence", "baseline_pass", "focused_pass",
                                        "archive_pass", "nonpassing_observations"), schema_rows)
    write_tsv(output / "type-observations.tsv", ("schema", "backend", "port", "type", "best_evidence", "witnesses"), type_rows)
    dump(output / "sources.json", {"report_root": str(root), "accepted": sources, "excluded": excluded})
    dump(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--focused", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(consolidate(args.reports, args.baseline, args.focused, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
