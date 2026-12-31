import copy
import json
from pathlib import Path

import pytest

import compare_adapters as comparison


def candidate(name, **values):
    metrics = {
        key: {"numerator": 1, "denominator": 10, "value": values.get(key, 0.5)}
        for key in comparison.METRICS
    }
    return {
        "name": name,
        "adapter_path": name,
        "status": "partial",
        "excluded_reason": None,
        "metrics": metrics,
        "failed_requests": 1,
        "artifacts": {},
    }


@pytest.mark.parametrize(
    "field,first,second",
    [
        ("message_leakage", 0.1, 0.2),
        ("unnecessary_masking", 0.1, 0.2),
        ("span_f1", 0.9, 0.8),
        ("processing_success", 0.9, 0.8),
    ],
)
def test_each_ranking_priority(field, first, second):
    a, b = candidate("a", **{field: first}), candidate("b", **{field: second})
    assert comparison.select_winners([a, b], ["same", "same"])[0] == ["a"]


def test_privacy_precedes_f1_and_uses_unrounded_values():
    a = candidate("a", message_leakage=0.10000001, span_f1=0.7)
    b = candidate("b", message_leakage=0.10000002, span_f1=1.0)
    assert comparison.select_winners([b, a], ["same", "same"])[0] == ["a"]


def test_ties_exclusions_and_input_mismatch():
    a, b = candidate("a"), candidate("b")
    assert comparison.select_winners([a, b], ["same", "same"])[0] == ["a", "b"]
    b["excluded_reason"] = "load failure"
    assert comparison.select_winners([a, b], ["same"])[0] == ["a"]
    a["excluded_reason"] = "load failure"
    assert comparison.select_winners([a, b], [])[0] == []
    assert (
        comparison.select_winners([candidate("a"), candidate("b")], ["one", "two"])[0]
        == []
    )


def metadata():
    return {
        "available_rows": 2,
        "selected_ids": ["one", "two"],
        "corpus_hashes": {"dev": "hash"},
        "model_revision": "base",
        "model_file_hashes": {},
        "prompt_version": "prompt",
        "extraction_instructions": "extract",
        "extraction_example": [],
        "inference_settings": "greedy",
        "config": {"split": "dev", "limit": None, "seed": 42, "max_tokens": 512},
    }


def test_complete_coverage_and_defined_metrics_are_required():
    summary = {
        "overall": candidate("a")["metrics"],
        "coverage": {"attempted": 2, "failed": 1},
    }
    assert comparison.exclusion_reason(summary, metadata()) is None
    summary["coverage"]["attempted"] = 1
    assert comparison.exclusion_reason(summary, metadata())
    summary["coverage"]["attempted"] = 2
    summary["overall"]["entity_recall"]["value"] = None
    assert comparison.exclusion_reason(summary, metadata())


@pytest.mark.parametrize(
    "field",
    [
        "selected_ids",
        "corpus_hashes",
        "model_revision",
        "prompt_version",
        "model_file_hashes",
    ],
)
def test_signature_detects_input_changes(field):
    changed = copy.deepcopy(metadata())
    changed[field] = "changed"
    assert comparison.signature(changed) != comparison.signature(metadata())


def test_main_runs_all_adapters_and_saves_provisional_report(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(
        comparison, "ADAPTERS", {"good": "good-adapter", "bad": "missing"}
    )
    (tmp_path / "experiment.json").write_text(json.dumps({"model_path": "model"}))
    calls = []

    def evaluate(config, stage):
        calls.append(config)
        assert stage == "evaluate"
        assert config["data_dir"] == str(tmp_path / "data-v3")
        assert config["split"] == "dev" and config["limit"] is None
        assert config["seed"] == 42
        if config["adapter_path"].endswith("missing"):
            return {
                "status": "failed",
                "artifacts": {},
                "failure_summary": {"load": "missing"},
            }
        out = Path(config["output_dir"])
        out.mkdir(parents=True)
        summary = {
            "overall": candidate("a")["metrics"],
            "coverage": {"attempted": 2, "failed": 1},
        }
        artifacts = {}
        for key, value in [("summary", summary), ("metadata", metadata())]:
            path = out / f"{key}.json"
            path.write_text(json.dumps(value))
            artifacts[key] = str(path)
        return {"status": "partial", "artifacts": artifacts, "failure_summary": {}}

    monkeypatch.setattr(comparison, "run_experiment", evaluate)
    assert (
        comparison.main() == 1
    )  # Incomplete comparison, although one adapter qualifies.
    assert len(calls) == 2
    saved = next(tmp_path.glob("outputs/adapter-comparison/*/comparison.json"))
    result = json.loads(saved.read_text())
    assert result["winners"] == ["good"] and result["provisional"] is True
    assert result["adapters"][1]["excluded_reason"]
    assert saved.with_suffix(".md").is_file()


def test_no_adapters_does_not_create_results(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison, "ADAPTERS", {})
    assert comparison.main() == 1
    assert "Add your new adapter paths" in capsys.readouterr().out
    assert not (tmp_path / "outputs").exists()
