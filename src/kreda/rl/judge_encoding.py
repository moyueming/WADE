

from __future__ import annotations

from kreda.rl.io import canonical, digest

ENCODING = "grade-judge-packed-v2"
FORMAT_GUIDE = """
INPUT FORMAT (the evidence and comparison criterion are unchanged):
The user message contains EVIDENCE, then COMPARISON. EVIDENCE is shared by both
continuations. Tables use the explicit column lists in table_columns. Attribute vectors
follow attribute_order exactly. Region IDs and relation IDs are arbitrary identifiers,
never preferences or chronological order. Region rows preserve predicates, intervals,
row_count, root_fraction, and statistics for every attribute. Each statistics row contains
valid_count, missing_count, mean, std, bin_counts. Null statistics remain unavailable;
no number has been rounded. Every histogram count, including zero bins, is present.
A relation row stores the result region, reference region, overlap_source and tv_source.
tv_source values follow attribute_order; null means the original empty map (no reference).
Each step result is [relation_id, previously_seen]. Previously_seen is specific to that
step and branch; it is not a permanent property of the region. Read all results in order.
Step rows contain step_index, action, outcome, source_id, results. Action objects retain
candidate_index, operator and column. EVIDENCE contains shared_prefix; COMPARISON contains
continuation_a followed by continuation_b. Read the common prefix followed by each branch.
Return exactly the original winner/confidence/reason JSON.
"""

STATS_FIELDS = ["valid_count", "missing_count", "mean", "std", "bin_counts"]
REGION_FIELDS = ["predicates", "intervals", "row_count", "root_fraction", "statistics"]
RELATION_FIELDS = ["region_id", "reference_id", "overlap_source", "tv_source"]
STEP_FIELDS = ["step_index", "action", "outcome", "source_id", "results"]


def encode_evidence(original, *, context, remaining_steps):
    attributes = sorted(original["histogram_edges"])
    
    region_order = sorted(original["regions"], key=lambda k: canonical(original["regions"][k]))
    names = {name: f"r{i}" for i, name in enumerate(region_order)}
    regions = {}
    for name in region_order:
        region = original["regions"][name]
        if set(region) != set(REGION_FIELDS) or set(region["statistics"]) != set(attributes):
            raise ValueError("unexpected region fields; refusing lossy compression")
        stats = []
        for attribute in attributes:
            values = region["statistics"][attribute]
            if set(values) != set(STATS_FIELDS):
                raise ValueError("unexpected statistics fields")
            stats.append([values[field] for field in STATS_FIELDS])
        regions[names[name]] = [region[f] for f in REGION_FIELDS[:-1]] + [stats]
    relation_rows = {}

    def relation(result):
        if set(result) != set(RELATION_FIELDS) | {"previously_seen"}:
            raise ValueError("unexpected result fields")
        tv = result["tv_source"]
        if tv and set(tv) != set(attributes):
            raise ValueError("incomplete distribution differences")
        row = [
            names[result["region_id"]],
            names.get(result["reference_id"]),
            result["overlap_source"],
            [tv[a] for a in attributes] if tv else None,
        ]
        key = canonical(row)
        relation_rows[key] = row
        return key

    sequences = [original[k] for k in ("shared_prefix", "continuation_a", "continuation_b")]
    for sequence in sequences:
        for step in sequence:
            for result in step["results"]:
                relation(result)
    relation_names = {key: f"e{i}" for i, key in enumerate(sorted(relation_rows))}
    relations = {relation_names[key]: relation_rows[key] for key in sorted(relation_rows)}

    def steps(sequence):
        rows = []
        for step in sequence:
            if set(step) != set(STEP_FIELDS):
                raise ValueError("unexpected step fields")
            rows.append(
                [
                    step["step_index"],
                    step["action"],
                    step["outcome"],
                    names.get(step["source_id"]),
                    [[relation_names[relation(r)], r["previously_seen"]] for r in step["results"]],
                ]
            )
        return rows

    shared = {
        "context": context,
        "remaining_steps": remaining_steps,
        "attribute_order": attributes,
        "table_columns": {
            "regions": REGION_FIELDS,
            "statistics": STATS_FIELDS,
            "relations": RELATION_FIELDS,
            "steps": STEP_FIELDS,
            "step_results": ["relation_id", "previously_seen"],
        },
        "root_id": names[original["root_id"]],
        "histogram_edges": original["histogram_edges"],
        "regions": regions,
        "relations": relations,
        "shared_prefix": steps(sequences[0]),
    }
    comparison = {"continuation_a": steps(sequences[1]), "continuation_b": steps(sequences[2])}
    return shared, comparison


def decode_evidence(shared, comparison):
    attributes = shared["attribute_order"]
    regions = {}
    for name, values in shared["regions"].items():
        row = dict(zip(REGION_FIELDS, values, strict=True))
        row["statistics"] = {
            attr: dict(zip(STATS_FIELDS, stats, strict=True))
            for attr, stats in zip(attributes, row["statistics"], strict=True)
        }
        regions[name] = row

    def steps(sequence):
        result = []
        for values in sequence:
            row = dict(zip(STEP_FIELDS, values, strict=True))
            expanded = []
            for relation_id, seen in row["results"]:
                entry = dict(zip(RELATION_FIELDS, shared["relations"][relation_id], strict=True))
                entry["tv_source"] = (
                    dict(zip(attributes, entry["tv_source"], strict=True))
                    if entry["tv_source"] is not None
                    else {}
                )
                entry["previously_seen"] = seen
                expanded.append(entry)
            row["results"] = expanded
            result.append(row)
        return result

    return {
        "root_id": shared["root_id"],
        "histogram_edges": shared["histogram_edges"],
        "regions": regions,
        "shared_prefix": steps(shared["shared_prefix"]),
        "continuation_a": steps(comparison["continuation_a"]),
        "continuation_b": steps(comparison["continuation_b"]),
    }


def semantic_evidence(evidence):
    
    names = {key: digest(value) for key, value in evidence["regions"].items()}

    def sequence(steps):
        return [
            {
                **step,
                "source_id": names.get(step["source_id"]),
                "results": [
                    {
                        **r,
                        "region_id": names[r["region_id"]],
                        "reference_id": names.get(r["reference_id"]),
                    }
                    for r in step["results"]
                ],
            }
            for step in steps
        ]

    return {
        "root_id": names[evidence["root_id"]],
        "regions": {names[k]: v for k, v in evidence["regions"].items()},
        "histogram_edges": evidence["histogram_edges"],
        **{
            key: sequence(evidence[key])
            for key in ("shared_prefix", "continuation_a", "continuation_b")
        },
    }


def task_content(task):
    encoding = task.get("encoding")
    if encoding is None:
        return canonical({k: v for k, v in task.items() if k not in {"pair_id", "orientation"}})
    if encoding == "grade-judge-cards-v3":
        return (
            "EVIDENCE\n"
            + task["shared"]
            + "\nCOMPARISON\nCONTINUATION A\n"
            + task["comparison"]["continuation_a"]
            + "\nCONTINUATION B\n"
            + task["comparison"]["continuation_b"]
        )
    if encoding != ENCODING:
        raise ValueError(f"unsupported judge encoding: {encoding}")
    return (
        "EVIDENCE\n" + canonical(task["shared"]) + "\nCOMPARISON\n" + canonical(task["comparison"])
    )
