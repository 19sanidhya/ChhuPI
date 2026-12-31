"""Shared validation and masking for redaction detectors."""

import json
from collections.abc import Callable
from itertools import pairwise
from typing import Literal, TypedDict, cast


class EntityMention(TypedDict):
    """Sensitive text identified by a detector, without original offsets."""

    text: str
    label: str


class EntitySpan(EntityMention):
    """An entity located in the original message by character offsets."""

    start: int
    end: int


type DetectorOutput = list[EntityMention] | list[EntitySpan]
type Detector = Callable[[str], DetectorOutput]


class RedactionSuccess(TypedDict):
    status: Literal["ok"]
    model_message: str
    masked_text: str
    spans: list[EntitySpan]


class FailureDetails(TypedDict):
    category: str
    reason: str


class RedactionFailure(TypedDict):
    status: Literal["error"]
    model_message: str
    failure: FailureDetails


type RedactionResult = RedactionSuccess | RedactionFailure


class DetectionError(ValueError):
    """A model-output failure with a stable diagnostic category."""

    def __init__(self, category: str, reason: str, model_message: str = ""):
        super().__init__(reason)
        self.category = category
        self.model_message = model_message


SUPPORTED_LABELS = frozenset(
    {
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
    }
)


def _redaction_failure(
    category: str, reason: str, model_message: str = ""
) -> RedactionFailure:
    return {
        "status": "error",
        "model_message": model_message,
        "failure": {"category": category, "reason": reason},
    }


def redact(text: str, model: Detector) -> RedactionResult:
    """Validate detector spans, then mask original character ranges atomically.

    Detections without offsets are aligned to every exact occurrence in the
    original text.
    """
    if text == "":
        return {"status": "ok", "model_message": "", "masked_text": "", "spans": []}
    try:
        detector_output = model(text)
    except DetectionError as exc:
        return _redaction_failure(exc.category, str(exc), exc.model_message)
    except TimeoutError as exc:
        return _redaction_failure("timeout", str(exc) or "Detector timed out.")
    except MemoryError as exc:
        return _redaction_failure(
            "memory_failure", str(exc) or "Detector ran out of memory."
        )
    except Exception as exc:  # noqa: BLE001 -- translate failures at the detector boundary
        # This boundary turns an external detector failure into a failed request.
        return _redaction_failure("unexpected_failure", f"{type(exc).__name__}: {exc}")

    model_message = getattr(detector_output, "model_message", None)
    if model_message is None:
        model_message = json.dumps(detector_output, ensure_ascii=False)
    validated_spans = _normalize_entity_spans(text, detector_output)
    if isinstance(validated_spans, dict):
        validated_spans["model_message"] = model_message
        return validated_spans

    masked_text = text
    for entity_span in reversed(validated_spans):
        masked_text = (
            masked_text[: entity_span["start"]]
            + f"[{entity_span['label']}]"
            + masked_text[entity_span["end"] :]
        )
    return {
        "status": "ok",
        "model_message": model_message,
        "masked_text": masked_text,
        "spans": validated_spans,
    }


def _normalize_entity_spans(
    original_text: str, detector_output: DetectorOutput
) -> list[EntitySpan] | RedactionFailure:
    """Validate all detections before allowing any replacement of the message."""
    if not isinstance(detector_output, list):
        return _redaction_failure(
            "malformed_output", "Expected a list of entity spans."
        )
    normalized_spans: list[EntitySpan] = []
    for detected_entity in detector_output:
        if (
            not isinstance(detected_entity, dict)
            or not isinstance(detected_entity.get("text"), str)
            or not detected_entity["text"]
            or not isinstance(detected_entity.get("label"), str)
        ):
            return _redaction_failure(
                "malformed_output", "Each span needs nonempty text and a string label."
            )
        if detected_entity["label"] not in SUPPORTED_LABELS:
            return _redaction_failure(
                "unsupported_label", "The detector returned an unsupported label."
            )
        entity_text = detected_entity["text"]
        entity_fields: dict[str, object] = dict(detected_entity)
        if "start" not in entity_fields and "end" not in entity_fields:
            start = original_text.find(entity_text)
            if start < 0:
                return _redaction_failure(
                    "nonexistent_text",
                    "The entity text is absent from the original message.",
                )
            while start >= 0:
                normalized_spans.append(
                    cast(
                        EntitySpan,
                        dict(entity_fields, start=start, end=start + len(entity_text)),
                    )
                )
                start = original_text.find(entity_text, start + 1)
            continue
        start, end = entity_fields.get("start"), entity_fields.get("end")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(original_text)
        ):
            return _redaction_failure(
                "invalid_offsets",
                "Expected a nonempty character range within the original message.",
            )
        if original_text[start:end] != entity_text:
            return _redaction_failure(
                "nonexistent_text", "The entity text does not match its original range."
            )
        normalized_spans.append(cast(EntitySpan, entity_fields))
    unique_spans = {
        (entity_span["start"], entity_span["end"], entity_span["label"]): entity_span
        for entity_span in normalized_spans
    }
    ordered_spans = sorted(
        unique_spans.values(),
        key=lambda entity_span: (entity_span["start"], entity_span["end"]),
    )
    if any(
        current_span["start"] < previous_span["end"]
        for previous_span, current_span in pairwise(ordered_spans)
    ):
        return _redaction_failure(
            "conflicting_spans", "Detector ranges overlap or disagree on a label."
        )
    return ordered_spans
