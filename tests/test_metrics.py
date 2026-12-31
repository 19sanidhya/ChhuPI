from redaction.core import redact
from redaction.evaluate import confidence_intervals, score_records, summarize


def record(identifier, text, gold, predicted, group=None):
    return {
        "row": {
            "id": identifier,
            "text": text,
            "spans": gold,
            "language": "hi",
            "suite": "support",
            "group_id": group or identifier,
        },
        "result": redact(text, lambda _: predicted),
        "latency_seconds": 0.2,
        "issue_tags": [],
    }


def span(text, start=0, label="PERSON"):
    return {"start": start, "end": start + len(text), "text": text, "label": label}


def test_full_coverage_wrong_label_protects_but_does_not_match():
    metrics = score_records(
        [record("a", "रीमा", [span("रीमा")], [span("रीमा", label="ADDRESS")])]
    )
    assert metrics["entity_recall"]["value"] == 1
    assert metrics["message_leakage"]["value"] == 0
    assert metrics["span_f1"]["value"] == 0
    assert (
        score_records(
            [record("a", "रीमा", [span("रीमा")], [span("रीमा", label="ADDRESS")])],
            "PERSON",
        )["entity_recall"]["value"]
        == 1
    )


def test_partial_and_failed_requests_remain_in_privacy_denominators():
    records = [
        record("partial", "Ravi", [span("Ravi")], [span("Rav")]),
        record("failed", "Ravi", [span("Ravi")], None),
        record("clean", "Hello", [], []),
    ]
    metrics = score_records(records)
    assert metrics["message_leakage"] == {"numerator": 2, "denominator": 2, "value": 1}
    assert metrics["entity_recall"]["value"] == 0
    assert metrics["leakage"]["value"] == 5 / 8
    assert metrics["processing_success"]["value"] == 2 / 3


def test_clean_false_positives_and_over_redaction():
    metrics = score_records(
        [
            record("a", "hello", [], [span("he")]),
            record("b", "world", [], []),
        ]
    )
    assert metrics["clean_false_positive"]["value"] == 0.5
    assert metrics["unnecessary_masking"]["value"] == 0.2
    assert metrics["message_leakage"]["value"] is None
    assert score_records([])["processing_success"]["value"] is None


def test_repeated_mentions_are_independent_entities():
    metrics = score_records(
        [record("a", "Ravi Ravi", [span("Ravi"), span("Ravi", 5)], [span("Ravi")])]
    )
    assert metrics["entity_recall"]["value"] == 0.5
    assert metrics["message_leakage"]["value"] == 1


def test_confidence_intervals_keep_variants_together_and_are_reproducible():
    records = [
        record("a", "Ravi", [span("Ravi")], [], "family"),
        record("b", "Ravi", [span("Ravi")], [span("Ravi")], "family"),
    ]
    intervals = confidence_intervals(records, draws=50)
    assert intervals == confidence_intervals(records, draws=50)
    assert intervals["message_leakage"] == {
        "low": 0.5,
        "high": 0.5,
        "groups": 1,
        "draws": 50,
    }
    assert confidence_intervals([]) == {}


def test_latency_uses_successful_requests_only():
    a = record("a", "hello", [], [])
    b = record("b", "world", [], [])
    failed = record("c", "Ravi", [span("Ravi")], None)
    b["latency_seconds"] = 0.8
    failed["latency_seconds"] = 99
    runtime = summarize([a, b, failed])["runtime"]
    assert runtime["successful_requests"] == 2
    assert runtime["latency_p50_seconds"] == 0.5
    assert runtime["latency_p95_seconds"] == 0.8
