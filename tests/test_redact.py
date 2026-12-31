import json

import pytest

from redaction import redact


def test_message_without_detections_is_unchanged():
    text = "  सहायता चाहिए। Order 42 costs ₹200.\n"
    assert redact(text, lambda _: []) == {
        "status": "ok",
        "model_message": "[]",
        "masked_text": text,
        "spans": [],
    }


@pytest.mark.parametrize(
    "label",
    [
        "PERSON",
        "ADDRESS",
        "PHONE",
        "EMAIL",
        "AADHAAR",
        "PAN",
        "BANK_ACCOUNT",
        "UPI_ID",
        "PASSWORD",
        "OTP",
        "CARD",
        "PASSPORT",
        "DRIVING_LICENCE",
    ],
)
def test_masks_an_original_range_for_each_supported_label(label):
    span = {"start": 2, "end": 8, "label": label, "text": "secret"}
    assert redact("🙂 secret!\n", lambda _: [span]) == {
        "status": "ok",
        "model_message": json.dumps([span], ensure_ascii=False),
        "masked_text": f"🙂 [{label}]!\n",
        "spans": [span],
    }


def test_orders_original_ranges_for_repeated_hindi_mentions():
    first = {"start": 2, "end": 7, "label": "PERSON", "text": "राहुल"}
    second = {"start": 9, "end": 14, "label": "PERSON", "text": "राहुल"}
    assert redact("🙂 राहुल, राहुल!\n", lambda _: [second, first]) == {
        "status": "ok",
        "model_message": json.dumps([second, first], ensure_ascii=False),
        "masked_text": "🙂 [PERSON], [PERSON]!\n",
        "spans": [first, second],
    }


def assert_failure(result, category):
    assert result["status"] == "error"
    assert result["failure"]["category"] == category
    assert result["failure"]["reason"]
    assert "masked_text" not in result


@pytest.mark.parametrize(
    "start,end", [(-1, 5), (0, 6), (2, 2), (3, 1), (True, 5), (0, 5.0), (None, 5)]
)
def test_rejects_invalid_offsets_without_returning_partial_masking(start, end):
    raw = {"start": start, "end": end, "text": "Rahul", "label": "PERSON"}
    assert_failure(redact("Rahul", lambda _: [raw]), "invalid_offsets")


@pytest.mark.parametrize(
    "raw", [None, "Rahul", {}, [None], [42], [{}], [{"text": 1, "label": "PERSON"}]]
)
def test_rejects_malformed_detector_output(raw):
    assert_failure(redact("Rahul", lambda _: raw), "malformed_output")


def test_rejects_unsupported_label():
    span = {"start": 0, "end": 5, "text": "Rahul", "label": "SECRET"}
    assert_failure(redact("Rahul", lambda _: [span]), "unsupported_label")


def test_rejects_text_that_does_not_match_original_range():
    span = {"start": 0, "end": 5, "text": "Neena", "label": "PERSON"}
    assert_failure(redact("Rahul", lambda _: [span]), "nonexistent_text")


def test_identical_detections_are_masked_once():
    span = {"start": 0, "end": 5, "text": "Rahul", "label": "PERSON"}
    assert redact("Rahul!", lambda _: [span, dict(span)]) == {
        "status": "ok",
        "model_message": json.dumps([span, dict(span)], ensure_ascii=False),
        "masked_text": "[PERSON]!",
        "spans": [span],
    }


@pytest.mark.parametrize(
    "second",
    [
        {"start": 0, "end": 5, "text": "Rahul", "label": "ADDRESS"},
        {"start": 2, "end": 5, "text": "hul", "label": "PERSON"},
    ],
)
def test_conflicting_overlaps_fail_instead_of_masking_partially(second):
    first = {"start": 0, "end": 5, "text": "Rahul", "label": "PERSON"}
    assert_failure(redact("Rahul!", lambda _: [first, second]), "conflicting_spans")


def test_text_only_detections_must_exist_in_original_text():
    assert_failure(
        redact("Hi Neena!", lambda _: [{"text": "Rahul", "label": "PERSON"}]),
        "nonexistent_text",
    )


def test_aligns_unique_text_without_mutating_detector_output():
    raw = {"text": "Rahul", "label": "PERSON"}
    assert redact("Hi Rahul!", lambda _: [raw]) == {
        "status": "ok",
        "model_message": json.dumps([raw], ensure_ascii=False),
        "masked_text": "Hi [PERSON]!",
        "spans": [{"start": 3, "end": 8, "text": "Rahul", "label": "PERSON"}],
    }
    assert raw == {"text": "Rahul", "label": "PERSON"}


@pytest.mark.parametrize(
    "error,category",
    [
        (TimeoutError("request timed out"), "timeout"),
        (MemoryError("allocation failed"), "memory_failure"),
        (RuntimeError("detector unavailable"), "unexpected_failure"),
    ],
)
def test_detector_errors_become_structured_failures(error, category):
    def detector(_):
        raise error

    assert_failure(redact("Rahul", detector), category)


def test_empty_message_succeeds_even_when_detector_is_unavailable():
    def unavailable(_):
        raise RuntimeError("unavailable")

    assert redact("", unavailable) == {
        "status": "ok",
        "model_message": "",
        "masked_text": "",
        "spans": [],
    }


def test_adjacent_entities_are_not_conflicting():
    spans = [
        {"start": 0, "end": 2, "text": "ab", "label": "PERSON"},
        {"start": 2, "end": 4, "text": "cd", "label": "ADDRESS"},
    ]
    assert redact("abcd", lambda _: spans)["masked_text"] == "[PERSON][ADDRESS]"
