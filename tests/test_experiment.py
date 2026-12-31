import json
from pathlib import Path

import pytest

from redaction import models


def make_corpus(tmp_path, dev_rows):
    corpus = tmp_path / "data"
    corpus.mkdir()
    for name, rows in [("train", []), ("dev", dev_rows), ("test", [])]:
        (corpus / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    return {
        "data_dir": str(corpus),
        "output_dir": str(tmp_path / "run"),
        "model_path": "unused",
        "model_revision": "fixture",
        "limit": 1,
        "seed": 42,
        "split": "dev",
        "max_tokens": 512,
    }


def row(identifier="one", text="Hi Rahul!", spans=None, language="en"):
    return {
        "id": identifier,
        "text": text,
        "language": language,
        "spans": spans
        if spans is not None
        else [{"text": "Rahul", "label": "PERSON", "start": 3, "end": 8}],
        "split": "development",
        "source": "fixture",
        "suite": "support",
        "validation_status": "automatic_only",
        "synthetic": True,
    }


def read_artifact(result, name):
    return json.loads(Path(result["artifacts"][name]).read_text())


def test_real_evaluation_path_saves_predictions_metrics_and_partial_report(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    reference = row()
    config = make_corpus(tmp_path, [reference, row("two", "Hello!", [])])
    monkeypatch.setattr(
        models, "load_qwen", lambda *args, **kwargs: lambda text: reference["spans"]
    )
    result = run_experiment(config, "evaluate")
    assert result["status"] == "partial"
    saved = Path(result["artifacts"]["predictions"]).read_text().splitlines()
    assert len(saved) == 1
    assert json.loads(saved[0])["model"] == "qwen"
    assert json.loads(saved[0])["model_revision"] == "fixture"
    assert json.loads(saved[0])["seed"] == 42
    assert json.loads(saved[0])["result"]["masked_text"] == "Hi [PERSON]!"
    summary = read_artifact(result, "summary")
    assert summary["overall"]["span_f1"] == {
        "numerator": 2,
        "denominator": 2,
        "value": 1.0,
    }
    assert summary["overall"]["leakage"]["value"] == 0
    report = Path(result["artifacts"]["report"]).read_text()
    assert "partial" in report
    assert "unavailable" in report


def test_final_evaluation_uses_only_test_split(tmp_path, monkeypatch):
    from redaction.experiment import run_experiment

    reference = row("held-out", "Hello!", [])
    reference["split"] = "test"
    config = make_corpus(tmp_path, [row()])
    (Path(config["data_dir"]) / "test.jsonl").write_text(json.dumps(reference) + "\n")
    config.update(split="test", limit=None)
    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: lambda text: [])
    result = run_experiment(config, "evaluate")
    assert result["status"] == "completed"
    metadata = read_artifact(result, "metadata")
    assert metadata["selected_ids"] == ["held-out"]
    assert metadata["config"]["split"] == "test"


def test_partial_wrong_label_and_extra_masking_have_independent_issue_tags(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    reference = row(
        text="ab ab XY!",
        spans=[
            {"start": 0, "end": 2, "text": "ab", "label": "PERSON"},
            {"start": 3, "end": 5, "text": "ab", "label": "PERSON"},
            {"start": 6, "end": 8, "text": "XY", "label": "PASSWORD"},
        ],
    )
    predictions = [
        {"start": 0, "end": 1, "text": "a", "label": "PERSON"},
        {"start": 3, "end": 5, "text": "ab", "label": "ADDRESS"},
        {"start": 8, "end": 9, "text": "!", "label": "PHONE"},
    ]
    config = make_corpus(tmp_path, [reference])
    monkeypatch.setattr(
        models, "load_qwen", lambda *args, **kwargs: lambda text: predictions
    )
    result = run_experiment(config, "evaluate")
    summary = read_artifact(result, "summary")
    assert summary["overall"]["span_f1"] == {
        "numerator": 0,
        "denominator": 6,
        "value": 0.0,
    }
    assert summary["overall"]["leakage"]["value"] == 0.5
    assert summary["overall"]["unnecessary_masking"]["value"] == pytest.approx(1 / 3)
    assert set(summary["failure_groups"]) == {
        "partial_spans",
        "wrong_labels",
        "missed_entities",
        "unnecessary_masking",
    }
    assert summary["by_language"]["en"] == summary["overall"]
    assert summary["by_label"]["PERSON"]["span_recall"]["denominator"] == 2
    report = Path(result["artifacts"]["report"]).read_text()
    assert "wrong_labels" in report
    assert "ab ab XY!" in report
    assert "By language" in report
    assert "By entity type" in report


def test_processing_failures_are_counted_and_do_not_become_safe_messages(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row(), row("negative", "Hello!", [])])
    config["limit"] = None

    def detect(text):
        if text == "Hi Rahul!":
            raise TimeoutError("fixture timeout")
        return []

    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: detect)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "partial"
    summary = read_artifact(result, "summary")
    assert summary["overall"]["processing_success"]["value"] == 0.5
    assert summary["overall"]["safe_messages"]["denominator"] == 2
    assert summary["overall"]["span_recall"]["value"] == 0
    assert summary["overall"]["message_leakage"]["value"] == 1
    assert summary["overall"]["entity_recall"]["value"] == 0
    assert summary["failure_groups"]["timeout"]["count"] == 1
    assert summary["coverage"]["failed_reference_entities"] == 1
    assert result["failure_summary"]["timeout"] == "1"


def test_cross_split_message_leakage_fails_before_loading_model(tmp_path, monkeypatch):
    from redaction.experiment import run_experiment

    reference = row()
    config = make_corpus(tmp_path, [reference])
    train = dict(reference, id="train-one", split="train")
    (Path(config["data_dir"]) / "train.jsonl").write_text(json.dumps(train) + "\n")

    def unavailable(*args, **kwargs):
        raise AssertionError("Must validate corpus before loading weights")

    monkeypatch.setattr(models, "load_qwen", unavailable)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "split_leakage" in result["failure_summary"]


@pytest.mark.parametrize(
    "change",
    [
        {"limit": 0},
        {"limit": True},
        {"seed": 1.5},
        {"split": "train"},
        {"model": "rules"},
    ],
)
def test_invalid_configuration_returns_a_visible_stage_failure(
    tmp_path, change, monkeypatch
):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row()])
    config.update(change)
    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: lambda text: [])
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "invalid_config" in result["failure_summary"]


def test_json_config_reuses_selection_but_preserves_each_run_and_metadata(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row(), row("two", "Hello!", [])])
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: lambda text: [])
    first = run_experiment(config_path, "evaluate")
    second = run_experiment(config_path, "evaluate")
    assert first["artifacts"]["predictions"] != second["artifacts"]["predictions"]
    metadata = read_artifact(first, "metadata")
    assert metadata["selected_ids"] == read_artifact(second, "metadata")["selected_ids"]
    assert metadata["model_revision"] == "fixture"
    assert len(metadata["corpus_hashes"]["dev.jsonl"]) == 64
    assert metadata["load_seconds"] >= 0
    assert metadata["inference_seconds"] >= 0
    assert metadata["peak_process_rss_bytes"] > 0
    assert "process lifetime" in metadata["memory_method"]
    assert metadata["judge_status"] == "unavailable"


def test_model_loading_failure_returns_failed_stage_not_an_empty_report(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row()])

    def unavailable(*args, **kwargs):
        raise MemoryError("fixture allocation failed")

    monkeypatch.setattr(models, "load_qwen", unavailable)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "model_load_failure" in result["failure_summary"]
    assert not result["artifacts"]


def test_artifact_write_failure_marks_stage_failed(tmp_path, monkeypatch):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row()])
    Path(config["output_dir"]).write_text("A file blocks this output directory")
    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: lambda text: [])
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "artifact_failure" in result["failure_summary"]


def test_missing_repeated_mention_is_grouped_separately(tmp_path, monkeypatch):
    from redaction.experiment import run_experiment

    spans = [
        {"text": "ab", "label": "PERSON", "start": 0, "end": 2},
        {"text": "ab", "label": "PERSON", "start": 3, "end": 5},
    ]
    config = make_corpus(tmp_path, [row(text="ab ab", spans=spans)])
    monkeypatch.setattr(
        models, "load_qwen", lambda *args, **kwargs: lambda text: spans[:1]
    )
    result = run_experiment(config, "evaluate")
    summary = read_artifact(result, "summary")
    assert set(summary["failure_groups"]) == {
        "missed_entities",
        "missed_repeated_mentions",
    }
    assert summary["overall"]["span_f1"]["value"] == pytest.approx(2 / 3)
    assert summary["overall"]["leakage"]["value"] == 0.5


def test_all_failed_requests_have_zero_scored_coverage_and_no_perfect_scores(
    tmp_path, monkeypatch
):
    from redaction.experiment import run_experiment

    config = make_corpus(tmp_path, [row()])
    monkeypatch.setattr(models, "load_qwen", lambda *args, **kwargs: lambda text: None)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    summary = read_artifact(result, "summary")
    assert summary["coverage"]["successful"] == 0
    assert summary["overall"]["span_f1"]["value"] == 0
    assert summary["overall"]["safe_messages"]["value"] == 0
    assert summary["overall"]["processing_success"]["value"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"spans": [{"text": "Rahul", "label": "PERSON", "start": 3, "end": 99}]},
        {"spans": [{"text": "Rahul", "label": "PERSON"}]},
        {"language": "fr"},
        {"split": "test"},
        {"source": None},
    ],
)
def test_invalid_corpus_rows_fail_before_inference(tmp_path, change, monkeypatch):
    from redaction.experiment import run_experiment

    reference = row()
    reference.update(change)
    config = make_corpus(tmp_path, [reference])

    def unavailable(*args, **kwargs):
        raise AssertionError("Bad corpus must be rejected before model I/O")

    monkeypatch.setattr(models, "load_qwen", unavailable)
    result = run_experiment(config, "evaluate")
    assert result["status"] == "failed"
    assert "invalid_corpus" in result["failure_summary"]
