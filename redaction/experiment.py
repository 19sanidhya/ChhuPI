"""Local experiment configuration, corpus I/O and evaluation orchestration."""

import hashlib
import json
import math
import random
import resource
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal, NotRequired, TypedDict, cast

from . import models
from .core import redact
from .evaluate import CorpusRow, EvaluationRecord, issue_tags, summarize, write_report
from .train import (
    DEFAULT_TRAINING,
    TrainingSettings,
    train_qwen,
)


class ExperimentConfig(TypedDict):
    data_dir: str
    output_dir: str
    model_path: str
    model_revision: str
    limit: int | None
    seed: int
    split: str
    max_tokens: NotRequired[int]
    model: NotRequired[str]
    training: NotRequired[TrainingSettings]
    adapter_path: NotRequired[str]


class ExperimentResult(TypedDict):
    status: Literal["completed", "partial", "failed"]
    artifacts: dict[str, str]
    failure_summary: dict[str, str]


class RunMetadata(TypedDict):
    started_at: str
    config: ExperimentConfig
    model_revision: str
    model_file_hashes: dict[str, str]
    adapter_file_hashes: dict[str, str]
    corpus_hashes: dict[str, str]
    available_rows: int
    selected_ids: list[str]
    prompt_version: str
    extraction_instructions: str
    extraction_example: list[dict[str, str]]
    inference_settings: str
    runtime_versions: dict[str, str]
    load_seconds: float
    inference_seconds: float
    peak_process_rss_bytes: int
    memory_method: str
    judge_status: str


class ExperimentError(ValueError):
    def __init__(self, category: str, reason: str):
        super().__init__(reason)
        self.category = category


def _read_corpus(data_dir: Path) -> tuple[dict[str, list[CorpusRow]], dict[str, str]]:
    corpus: dict[str, list[CorpusRow]] = {}
    hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    for split, expected_split in [
        ("train", "train"),
        ("dev", "development"),
        ("test", "test"),
    ]:
        path = data_dir / f"{split}.jsonl"
        contents = path.read_bytes()
        hashes[path.name] = hashlib.sha256(contents).hexdigest()
        rows = []
        for line_number, line in enumerate(contents.decode("utf-8").splitlines(), 1):
            raw_row = json.loads(line)
            if (
                not isinstance(raw_row, dict)
                or any(
                    not isinstance(raw_row.get(key), str) or not raw_row[key]
                    for key in ("id", "text", "language", "source", "suite")
                )
                or raw_row.get("split") != expected_split
                or raw_row.get("language") not in {"hi", "hi-en", "en"}
            ):
                raise ExperimentError(
                    "invalid_corpus", f"{path.name}:{line_number}: invalid row metadata"
                )
            spans = raw_row.get("spans")
            if not isinstance(spans, list) or any(
                not isinstance(span, dict) or "start" not in span or "end" not in span
                for span in spans
            ):
                raise ExperimentError(
                    "invalid_corpus",
                    f"{path.name}:{line_number}: missing explicit reference spans",
                )
            validated = redact(raw_row["text"], lambda _, spans=spans: spans)
            if validated["status"] != "ok" or len(validated["spans"]) != len(spans):
                raise ExperimentError(
                    "invalid_corpus",
                    f"{path.name}:{line_number}: invalid reference spans",
                )
            if raw_row["id"] in seen_ids:
                raise ExperimentError(
                    "duplicate_id", f"Repeated row ID: {raw_row['id']}"
                )
            if raw_row["text"] in seen_text and seen_text[raw_row["text"]] != split:
                raise ExperimentError(
                    "split_leakage",
                    f"Exact text shared with {seen_text[raw_row['text']]}: {raw_row['id']}",
                )
            seen_ids.add(raw_row["id"])
            seen_text[raw_row["text"]] = split
            rows.append(cast(CorpusRow, raw_row))
        corpus[split] = rows
    return corpus, hashes


def _read_config(config: ExperimentConfig | str | Path, stage: str) -> ExperimentConfig:
    base_dir = Path.cwd()
    if isinstance(config, (str, Path)):
        config_path = Path(config).resolve()
        base_dir = config_path.parent
        config = json.loads(config_path.read_text())
    if not isinstance(config, dict) or stage not in {"train", "evaluate"}:
        raise ExperimentError(
            "invalid_config", "Supported stages are train and evaluate."
        )
    if config.get("model", "qwen") != "qwen" or config.get("split") not in {
        "dev",
        "test",
    }:
        raise ExperimentError(
            "invalid_config",
            "The supported model is qwen; evaluation uses dev or test.",
        )
    for key in ("seed", "max_tokens"):
        if type(config.get(key)) is not int or (
            key == "max_tokens" and config[key] <= 0
        ):
            raise ExperimentError("invalid_config", f"Invalid {key}")
    limit = config.get("limit")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ExperimentError(
            "invalid_config", "limit must be a positive integer or null."
        )
    resolved = dict(config)
    resolved["limit"] = limit
    for key in ("data_dir", "output_dir", "model_path"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ExperimentError("invalid_config", f"Missing {key}")
        resolved[key] = str((base_dir / config[key]).resolve())
    if (
        not isinstance(config.get("model_revision"), str)
        or not config["model_revision"]
    ):
        raise ExperimentError("invalid_config", "Record the pinned model revision.")
    if stage == "train":
        defaults = DEFAULT_TRAINING
        raw_training = config.get("training", {})
        if not isinstance(raw_training, dict) or set(raw_training) - set(defaults):
            raise ExperimentError(
                "invalid_config", "Unknown or invalid training settings."
            )
        training = {**defaults, **raw_training}
        for name, value in training.items():
            if name == "learning_rate":
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ExperimentError(
                        "invalid_config", "learning_rate must be finite and positive."
                    )
            elif type(value) is not int or value < (
                0 if name == "warmup_timing_updates" else 1
            ):
                raise ExperimentError(
                    "invalid_config", f"Invalid training setting: {name}"
                )
        resolved["training"] = training
    if config.get("adapter_path") is not None:
        if not isinstance(config["adapter_path"], str) or not config["adapter_path"]:
            raise ExperimentError(
                "invalid_config", "adapter_path must be a nonempty string."
            )
        resolved["adapter_path"] = str((base_dir / config["adapter_path"]).resolve())
        adapter_metadata = json.loads(
            (Path(resolved["adapter_path"]) / "training_metadata.json").read_text()
        )
        if (
            not isinstance(adapter_metadata, dict)
            or adapter_metadata.get("model_revision") != config["model_revision"]
        ):
            raise ExperimentError(
                "invalid_config", "Adapter and base checkpoint revisions differ."
            )
    output_dir = Path(resolved["output_dir"])
    protected_keys = ["data_dir", "model_path"]
    if config.get("adapter_path"):
        protected_keys.append("adapter_path")
    for key in protected_keys:
        protected_dir = Path(resolved[key])
        if output_dir.is_relative_to(protected_dir):
            raise ExperimentError(
                "invalid_config",
                "Output directory must be separate from the contents of data, model and adapter directories.",
            )
    return cast(ExperimentConfig, resolved)


def _file_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.glob("*")):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".bin", ".txt"}:
            digest = hashlib.sha256()
            with path.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[path.name] = digest.hexdigest()
    return hashes


def run_experiment(
    config: ExperimentConfig | str | Path, stage: str
) -> ExperimentResult:
    try:
        config = _read_config(config, stage)
        corpus, corpus_hashes = _read_corpus(Path(config["data_dir"]))
    except ExperimentError as exc:
        return {
            "status": "failed",
            "artifacts": {},
            "failure_summary": {exc.category: str(exc)},
        }
    except (OSError, ValueError, UnicodeError) as exc:
        return {
            "status": "failed",
            "artifacts": {},
            "failure_summary": {"input_failure": str(exc)},
        }
    extraction_metadata = {
        "prompt_version": models.PROMPT_VERSION,
        "extraction_instructions": models.EXTRACTION_INSTRUCTIONS,
        "extraction_example": models.EXTRACTION_EXAMPLE,
    }
    started_at = datetime.now(UTC)
    output_dir = Path(config["output_dir"]) / started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    if stage == "train":
        sample_size = config["training"]["sample_size"]
        if sample_size > len(corpus["train"]):
            return {
                "status": "failed",
                "artifacts": {},
                "failure_summary": {
                    "invalid_config": "Training sample_size exceeds available training rows."
                },
            }
        selected = random.Random(config["seed"]).sample(
            corpus["train"], len(corpus["train"])
        )[:sample_size]
        try:
            parent_hashes = (
                _file_hashes(Path(config["adapter_path"]))
                if config.get("adapter_path")
                else {}
            )
            result = train_qwen(config, selected, output_dir)
            metadata = {
                "config": config,
                "parent_adapter": config.get("adapter_path"),
                "parent_adapter_hashes": parent_hashes,
                "optimizer_state": "fresh",
                "corpus_hashes": corpus_hashes,
                "model_revision": config["model_revision"],
                "model_file_hashes": _file_hashes(Path(config["model_path"])),
                "selected_ids": [row["id"] for row in selected],
                **extraction_metadata,
                "runtime_versions": {
                    name: version(name) for name in ("torch", "transformers", "peft")
                },
                "peak_process_rss_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
                "memory_method": "Process lifetime high-water RSS includes loading; MPS sampled allocations are recorded separately.",
                "framework": "pytorch",
                "base_precision": "float16",
                "training_precision": "float32 trainable weights; MPS float16 autocast with gradient scaling",
                "adapter_precision": "float32",
            }
            metadata_path = output_dir / "metadata.json"
            metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
            (
                Path(result["artifacts"]["adapter"]) / "training_metadata.json"
            ).write_text(metadata_path.read_text())
            result["artifacts"]["metadata"] = str(metadata_path)
            return result
        except Exception as exc:  # noqa: BLE001 -- expose external training/runtime failures as a failed stage
            artifacts = {
                path.stem: str(path)
                for path in output_dir.glob("*.json*")
                if path.is_file()
            }
            return {
                "status": "failed",
                "artifacts": artifacts,
                "failure_summary": {"training_failure": f"{type(exc).__name__}: {exc}"},
            }
    rows = corpus[config["split"]]
    selected_rows = random.Random(config["seed"]).sample(rows, len(rows))[
        : config["limit"]
    ]
    load_start = perf_counter()
    try:
        detector = models.load_qwen(
            config["model_path"],
            max_tokens=config["max_tokens"],
            **(
                {"adapter_path": config["adapter_path"]}
                if config.get("adapter_path")
                else {}
            ),
        )
    except Exception as exc:  # noqa: BLE001 -- report failures at the external model-loader boundary
        return {
            "status": "failed",
            "artifacts": {},
            "failure_summary": {"model_load_failure": f"{type(exc).__name__}: {exc}"},
        }
    load_seconds = perf_counter() - load_start
    records: list[EvaluationRecord] = []
    artifacts = {
        name: str(output_dir / filename)
        for name, filename in [
            ("predictions", "predictions.jsonl"),
            ("summary", "summary.json"),
            ("report", "report.md"),
            ("metadata", "metadata.json"),
        ]
    }
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        with Path(artifacts["predictions"]).open(
            "w", encoding="utf-8"
        ) as prediction_file:
            for row in selected_rows:
                start = perf_counter()
                result = redact(row["text"], detector)
                record: EvaluationRecord = {
                    "model": config.get("model", "qwen"),
                    "model_path": config["model_path"],
                    "model_revision": config["model_revision"],
                    "seed": config["seed"],
                    "adapter_path": config.get("adapter_path"),
                    "row": row,
                    "result": result,
                    "latency_seconds": perf_counter() - start,
                    "issue_tags": issue_tags(row, result),
                }
                records.append(record)
                prediction_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                prediction_file.flush()
        summary = summarize(records)
        status = (
            "failed"
            if not summary["coverage"]["successful"]
            else "partial"
            if len(selected_rows) < len(rows) or summary["coverage"]["failed"]
            else "completed"
        )
        model_path = Path(config["model_path"])
        model_files = _file_hashes(model_path)
        metadata: RunMetadata = {
            "started_at": started_at.isoformat(),
            "config": config,
            "model_revision": config["model_revision"],
            "model_file_hashes": model_files,
            "adapter_file_hashes": _file_hashes(Path(config["adapter_path"]))
            if config.get("adapter_path")
            else {},
            "corpus_hashes": corpus_hashes,
            "available_rows": len(rows),
            "selected_ids": [row["id"] for row in selected_rows],
            **extraction_metadata,
            "inference_settings": "PyTorch MPS FP16 Qwen3-1.7B; greedy temperature=0; enable_thinking=False; max_input_tokens=4096; timeout_seconds=60 checked between token yields (cannot interrupt a stalled native operation)",
            "runtime_versions": {
                name: version(name) for name in ("torch", "transformers", "peft")
            },
            "load_seconds": load_seconds,
            "inference_seconds": sum(record["latency_seconds"] for record in records),
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            "memory_method": "resource.getrusage(RUSAGE_SELF).ru_maxrss: process lifetime high-water RSS; includes runtime/model loading, not isolated GPU allocation",
            "judge_status": "unavailable",
        }
        summary["runtime"]["peak_process_rss_bytes"] = metadata[
            "peak_process_rss_bytes"
        ]
        Path(artifacts["summary"]).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        Path(artifacts["metadata"]).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report = write_report(status, summary, records)
        report += (
            "\n## Configuration and resources\n\n```json\n"
            + json.dumps(metadata, indent=2, ensure_ascii=False)
            + "\n```\n"
        )
        Path(artifacts["report"]).write_text(report, encoding="utf-8")
        return {
            "status": status,
            "artifacts": artifacts,
            "failure_summary": {
                tag: str(group["count"])
                for tag, group in summary["failure_groups"].items()
            },
        }
    except OSError as exc:
        return {
            "status": "failed",
            "artifacts": {
                name: path for name, path in artifacts.items() if Path(path).is_file()
            },
            "failure_summary": {"artifact_failure": str(exc)},
        }
