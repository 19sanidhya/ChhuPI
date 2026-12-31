"""Compact reference scoring and local reports; Gemma judging comes in S5."""

import json
import random
import statistics
from collections import Counter, defaultdict
from typing import NotRequired, TypedDict

from .core import SUPPORTED_LABELS, EntitySpan, RedactionResult


class CorpusRow(TypedDict):
    id: str
    text: str
    language: str
    spans: list[EntitySpan]
    split: str
    source: str
    suite: str
    group_id: NotRequired[str]


class EvaluationRecord(TypedDict):
    model: str
    model_path: str
    model_revision: str
    adapter_path: str | None
    seed: int
    row: CorpusRow
    result: RedactionResult
    latency_seconds: float
    issue_tags: list[str]


class Metric(TypedDict):
    numerator: int
    denominator: int
    value: float | None


type Metrics = dict[str, Metric]


class FailureGroup(TypedDict):
    count: int
    denominator: int
    rate: float | None
    example_ids: list[str]


class EvaluationSummary(TypedDict):
    overall: Metrics
    by_language: dict[str, Metrics]
    by_label: dict[str, Metrics]
    by_suite: dict[str, Metrics]
    failure_groups: dict[str, FailureGroup]
    coverage: dict[str, int]
    confidence_intervals: dict[str, dict[str, float | int | None]]
    runtime: dict[str, float | int | None]


def _ratio(numerator: int, denominator: int) -> Metric:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _positions(spans: list[EntitySpan]) -> set[int]:
    return {
        position for span in spans for position in range(span["start"], span["end"])
    }


def _entities(spans: list[EntitySpan]) -> set[tuple[int, int, str]]:
    return {(span["start"], span["end"], span["label"]) for span in spans}


def _counts(record: EvaluationRecord, label: str | None = None) -> Counter[str]:
    """Count every attempt. A failed request exposes all its reference entities."""
    result, row = record["result"], record["row"]
    ok = result["status"] == "ok"
    all_predictions = result["spans"] if ok else []
    references = [s for s in row["spans"] if label is None or s["label"] == label]
    predictions = [s for s in all_predictions if label is None or s["label"] == label]
    gold, predicted = _positions(references), _positions(predictions)
    # Protection is independent of category correctness; F1 still requires it.
    protected = _positions(all_predictions)
    positive = bool(references)
    return Counter(
        attempted=1,
        successful=int(ok),
        positive=int(positive),
        clean=int(not positive),
        gold=len(references),
        predicted=len(predictions),
        tp=len(_entities(references) & _entities(predictions)),
        protected=sum(_positions([span]) <= protected for span in references),
        leaked=len(gold - protected),
        sensitive=len(gold),
        leaked_messages=int(positive and bool(gold - protected)),
        unnecessary=len(predicted - _positions(row["spans"])),
        nonsensitive=len(row["text"]) - len(_positions(row["spans"])),
        safe=int(ok and not (gold - protected)),
        clean_changed=int(not positive and ok and bool(predictions)),
    )


def _metrics(counts: Counter[str]) -> Metrics:
    return {
        "message_leakage": _ratio(counts["leaked_messages"], counts["positive"]),
        "entity_recall": _ratio(counts["protected"], counts["gold"]),
        "unnecessary_masking": _ratio(counts["unnecessary"], counts["nonsensitive"]),
        "span_f1": _ratio(2 * counts["tp"], counts["predicted"] + counts["gold"]),
        "processing_success": _ratio(counts["successful"], counts["attempted"]),
        "clean_false_positive": _ratio(counts["clean_changed"], counts["clean"]),
        "span_precision": _ratio(counts["tp"], counts["predicted"]),
        "span_recall": _ratio(counts["tp"], counts["gold"]),
        "leakage": _ratio(counts["leaked"], counts["sensitive"]),
        "safe_messages": _ratio(counts["safe"], counts["attempted"]),
    }


def score_records(records: list[EvaluationRecord], label: str | None = None) -> Metrics:
    return _metrics(sum((_counts(record, label) for record in records), Counter()))


def confidence_intervals(
    records: list[EvaluationRecord], draws: int = 1000, seed: int = 42
) -> dict[str, dict[str, float | int | None]]:
    """Overall 95% cluster-bootstrap intervals; variants share one sampling unit."""
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        row = record["row"]
        groups[row.get("group_id", row["id"])].update(_counts(record))
    if not groups:
        return {}
    rng = random.Random(seed)
    values: dict[str, list[float]] = defaultdict(list)
    clusters = list(groups.values())
    for _ in range(draws):
        counts = sum(rng.choices(clusters, k=len(clusters)), Counter())
        for name, metric in _metrics(counts).items():
            if metric["value"] is not None:
                values[name].append(metric["value"])
    intervals = {}
    for name, samples in values.items():
        samples.sort()
        intervals[name] = {
            "low": samples[int(0.025 * (len(samples) - 1))],
            "high": samples[int(0.975 * (len(samples) - 1))],
            "groups": len(groups),
            "draws": draws,
        }
    return intervals


def issue_tags(row: CorpusRow, result: RedactionResult) -> list[str]:
    if result["status"] == "error":
        return [result["failure"]["category"]]
    predicted_spans = result["spans"]
    tags = set()
    for reference in row["spans"]:
        overlaps = [
            prediction
            for prediction in predicted_spans
            if prediction["start"] < reference["end"]
            and reference["start"] < prediction["end"]
        ]
        if not overlaps:
            tags.add("missed_entities")
            if any(
                prediction["text"] == reference["text"]
                and prediction["label"] == reference["label"]
                for prediction in predicted_spans
            ):
                tags.add("missed_repeated_mentions")
        for prediction in overlaps:
            if prediction["label"] != reference["label"]:
                tags.add("wrong_labels")
            if (prediction["start"], prediction["end"]) != (
                reference["start"],
                reference["end"],
            ):
                tags.add("partial_spans")
    if _positions(predicted_spans) - _positions(row["spans"]):
        tags.add("unnecessary_masking")
    return sorted(tags)


def summarize(records: list[EvaluationRecord]) -> EvaluationSummary:
    failure_groups: dict[str, FailureGroup] = {}
    for record in records:
        for tag in record["issue_tags"]:
            group = failure_groups.setdefault(
                tag,
                {
                    "count": 0,
                    "denominator": len(records),
                    "rate": None,
                    "example_ids": [],
                },
            )
            group["count"] += 1
            group["rate"] = group["count"] / len(records)
            if len(group["example_ids"]) < 2:
                group["example_ids"].append(record["row"]["id"])
    successful_latencies = sorted(
        r["latency_seconds"] for r in records if r["result"]["status"] == "ok"
    )
    return {
        "overall": score_records(records),
        "confidence_intervals": confidence_intervals(records),
        "runtime": {
            "successful_requests": len(successful_latencies),
            "latency_p50_seconds": statistics.median(successful_latencies)
            if successful_latencies
            else None,
            "latency_p95_seconds": successful_latencies[
                max(0, (95 * len(successful_latencies) + 99) // 100 - 1)
            ]
            if successful_latencies
            else None,
        },
        "coverage": {
            "attempted": len(records),
            "successful": sum(record["result"]["status"] == "ok" for record in records),
            "failed": sum(record["result"]["status"] == "error" for record in records),
            "reference_entities_attempted": sum(
                len(record["row"]["spans"]) for record in records
            ),
            "failed_reference_entities": sum(
                len(record["row"]["spans"])
                for record in records
                if record["result"]["status"] == "error"
            ),
        },
        "by_language": {
            language: score_records(
                [record for record in records if record["row"]["language"] == language]
            )
            for language in sorted({record["row"]["language"] for record in records})
        },
        "by_suite": {
            suite: score_records(
                [record for record in records if record["row"]["suite"] == suite]
            )
            for suite in sorted({record["row"]["suite"] for record in records})
        },
        "by_label": {
            label: {
                name: metric
                for name, metric in score_records(records, label).items()
                if name.startswith("span_")
                or name in ("entity_recall", "message_leakage")
            }
            for label in sorted(SUPPORTED_LABELS)
        },
        "failure_groups": failure_groups,
    }


def write_report(
    status: str, summary: EvaluationSummary, records: list[EvaluationRecord]
) -> str:
    lines = [
        f"# Redaction evaluation — {status}",
        "",
        "Judge assessment: unavailable (S5 pending).",
        "",
        "Reference labels are automatically checked, not human reviewed.",
        "Synthetic benchmark results do not establish real-conversation reliability.",
        "",
        "| Metric | Numerator | Denominator | Value |",
        "|---|---:|---:|---:|",
    ]
    for name, metric in summary["overall"].items():
        value = "N/A" if metric["value"] is None else f"{metric['value']:.4f}"
        lines.append(
            f"| {name} | {metric['numerator']} | {metric['denominator']} | {value} |"
        )
    lines.extend(
        [
            "",
            "All attempts count. Failed positive requests are treated as fully exposed.",
            "Message leakage uses positive messages only. Entity recall ignores category correctness; exact-span F1 does not.",
            "Clean false positives and unnecessary masking measure changes made, so read them alongside processing success.",
            "95% intervals use 1,000 group-bootstrap draws (seed 42). Small samples and zero observed leaks do not establish zero risk.",
            "",
            "## Confidence intervals and runtime",
            "",
            "```json",
            json.dumps(
                {
                    "ci95": summary["confidence_intervals"],
                    "runtime": summary["runtime"],
                },
                indent=2,
            ),
            "```",
            "",
            "## Coverage",
            "",
            "```json",
            json.dumps(summary["coverage"], indent=2),
            "```",
        ]
    )
    for title, groups in [
        ("By language", summary["by_language"]),
        ("By entity type", summary["by_label"]),
        ("By suite", summary["by_suite"]),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Group | Message leakage | Entity recall | Over-redaction | F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for group_name, metrics in groups.items():
            values = [
                "N/A"
                if key not in metrics or metrics[key]["value"] is None
                else f"{metrics[key]['value']:.4f}"
                for key in (
                    "message_leakage",
                    "entity_recall",
                    "unnecessary_masking",
                    "span_f1",
                )
            ]
            lines.append("| " + " | ".join([group_name, *values]) + " |")
    lines.extend(
        [
            "",
            "## Failure groups",
            "",
            "Rates use all attempted messages; multiple tags may apply to one message.",
        ]
    )
    for tag, group in summary["failure_groups"].items():
        lines.extend(["", f"### {tag}: {group['count']}/{group['denominator']}", ""])
        for record in records:
            if record["row"]["id"] in group["example_ids"]:
                lines.extend(
                    ["```json", json.dumps(record, ensure_ascii=False, indent=2), "```"]
                )
    return "\n".join(lines) + "\n"
