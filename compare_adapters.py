"""Edit ADAPTERS, then run: .venv/bin/python compare_adapters.py."""

import gc
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast

import torch

from redaction.evaluate import EvaluationSummary, Metrics
from redaction.experiment import RunMetadata, run_experiment

ROOT = Path(__file__).resolve().parent
# Add adapters created by this project after training.
ADAPTERS: dict[str, str] = {}

METRICS = (
    "message_leakage",
    "entity_recall",
    "unnecessary_masking",
    "span_f1",
    "processing_success",
)


class Candidate(TypedDict):
    name: str
    adapter_path: str
    status: str
    excluded_reason: str | None
    metrics: Metrics
    failed_requests: int | None
    artifacts: dict[str, str]


def ranking_key(metrics: Metrics) -> tuple[float, float, float, float]:
    """Unrounded lexicographic ordering; smaller is better."""
    return (
        cast(float, metrics["message_leakage"]["value"]),
        cast(float, metrics["unnecessary_masking"]["value"]),
        -cast(float, metrics["span_f1"]["value"]),
        -cast(float, metrics["processing_success"]["value"]),
    )


def exclusion_reason(summary: EvaluationSummary, metadata: RunMetadata) -> str | None:
    count = summary["coverage"]["attempted"]
    if (
        not count
        or count != metadata["available_rows"]
        or count != len(set(metadata["selected_ids"]))
    ):
        return "Evaluation did not attempt every development row."
    if any(
        summary["overall"][key]["value"] is None
        or not math.isfinite(summary["overall"][key]["value"])
        for key in METRICS
    ):
        return "A required metric is undefined or non-finite."
    return None


def signature(metadata: RunMetadata) -> str:
    fields = (
        "selected_ids",
        "corpus_hashes",
        "model_revision",
        "model_file_hashes",
        "prompt_version",
        "extraction_instructions",
        "extraction_example",
        "inference_settings",
    )
    inputs = {key: metadata[key] for key in fields}
    inputs["settings"] = {
        key: metadata["config"][key] for key in ("split", "limit", "seed", "max_tokens")
    }
    return json.dumps(inputs, sort_keys=True)


def select_winners(
    candidates: list[Candidate], signatures: list[str]
) -> tuple[list[str], str | None]:
    if len(set(signatures)) > 1:
        return [], "Evaluation inputs differ; no winner can be selected."
    eligible = [c for c in candidates if c["excluded_reason"] is None]
    if not eligible:
        return [], "No adapter has a complete, scorable evaluation."
    best = min(ranking_key(c["metrics"]) for c in eligible)
    return [c["name"] for c in eligible if ranking_key(c["metrics"]) == best], None


def main() -> int:
    if not ADAPTERS:
        print("Add your new adapter paths to ADAPTERS before comparing.")
        return 1
    config = json.loads((ROOT / "experiment.json").read_text())
    config.update(data_dir=str(ROOT / "data-v3"), split="dev", limit=None, seed=42)
    config["model_path"] = str(ROOT / config["model_path"])
    destination = (
        ROOT
        / "outputs/adapter-comparison"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    destination.mkdir(parents=True, exist_ok=False)
    candidates: list[Candidate] = []
    signatures = []
    for index, (name, adapter) in enumerate(ADAPTERS.items(), 1):
        print(f"Evaluating {name} ({index}/{len(ADAPTERS)})", flush=True)
        adapter_path = str(ROOT / adapter)
        result = run_experiment(
            {
                **config,
                "adapter_path": adapter_path,
                "output_dir": str(destination / f"adapter-{index}"),
            },
            "evaluate",
        )
        candidate: Candidate = {
            "name": name,
            "adapter_path": adapter_path,
            "status": result["status"],
            "excluded_reason": None,
            "metrics": {},
            "failed_requests": None,
            "artifacts": result["artifacts"],
        }
        summary: EvaluationSummary | None = None
        try:
            if "summary" in result["artifacts"]:
                summary = json.loads(Path(result["artifacts"]["summary"]).read_text())
                candidate["metrics"] = {key: summary["overall"][key] for key in METRICS}
                candidate["failed_requests"] = summary["coverage"]["failed"]
            if result["status"] == "failed":
                candidate["excluded_reason"] = json.dumps(result["failure_summary"])
            else:
                if summary is None:
                    raise ValueError("Missing evaluation summary.")
                metadata: RunMetadata = json.loads(
                    Path(result["artifacts"]["metadata"]).read_text()
                )
                candidate["excluded_reason"] = exclusion_reason(summary, metadata)
                if candidate["excluded_reason"] is None:
                    signatures.append(signature(metadata))
        except (OSError, ValueError, KeyError) as exc:
            candidate["excluded_reason"] = (
                f"Could not verify evaluation artifacts: {exc}"
            )
        candidates.append(candidate)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    winners, error = select_winners(candidates, signatures)
    provisional = bool(winners) and any(
        c["excluded_reason"] is not None for c in candidates
    )
    comparison = {
        "ranking": "Lowest message leakage, lowest unnecessary masking, highest span F1, highest processing success; exact ties share the win.",
        "winners": winners,
        "winning_adapter_paths": [
            c["adapter_path"] for c in candidates if c["name"] in winners
        ],
        "provisional": provisional,
        "error": error,
        "adapters": candidates,
    }
    lines = [
        "# Adapter comparison",
        "",
        comparison["ranking"],
        "",
        "All data-v3 development rows; seed 42. Failed requests count in privacy scores.",
        "",
        "| Adapter | Status | Message leakage ↓ | Entity recall ↑ | Unnecessary masking ↓ | F1 ↑ | Processing success ↑ | Failed requests |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in candidates:
        values = [
            "N/A"
            if c["metrics"].get(key, {}).get("value") is None
            else f"{c['metrics'][key]['value']:.4%}"
            for key in METRICS
        ]
        lines.append(
            "| "
            + " | ".join([c["name"], c["status"], *values, str(c["failed_requests"])])
            + " |"
        )
    lines += [
        "",
        error
        or f"{'Provisional winner(s)' if provisional else 'Winner(s)'}: {', '.join(winners)}",
        "",
        "Winner selection uses unrounded values. A partial status can mean individual request failures despite full row coverage.",
        "",
        "These synthetic benchmark scores do not establish real-world reliability. Request failures are retained; excluded adapters cannot win.",
        "",
    ]
    for c in candidates:
        if c["excluded_reason"]:
            lines.append(f"- {c['name']} excluded: {c['excluded_reason']}")
        if "report" in c["artifacts"]:
            lines.append(f"- [{c['name']} detailed report]({c['artifacts']['report']})")
    (destination / "comparison.json").write_text(json.dumps(comparison, indent=2))
    report = "\n".join(lines) + "\n"
    (destination / "comparison.md").write_text(report)
    print(report)
    print("Saved comparison:", destination)
    return 0 if winners and not provisional else 1


if __name__ == "__main__":
    raise SystemExit(main())
